"""
What an instruction asks for, and the search for its shortest plan.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from heapq import heappop, heappush

from krrood.adapters.json_serializer import (
    DataclassJSONSerializer,
    SubclassJSONSerializer,
)
from krrood.patterns.classproperty import classproperty
from typing_extensions import Any, Iterator, Self, Sequence

from cramspeech.plan_dataset.actions import (
    ActionDefinition,
    ActionTransitionEngine,
)
from cramspeech.plan_dataset.exceptions import (
    GoalSizeOutOfRange,
)
from cramspeech.plan_dataset.simulation import (
    BeliefOracle,
    FailureKind,
    GuestName,
    ObjectLocation,
    PersonState,
    SymbolicState,
    TruthOracle,
)
from cramspeech.planning_core.exceptions import PlanLanguageError
from cramspeech.planning_core.plan_language import (
    AskStep,
    CommandPlan,
    FindObjectStep,
    InstructionPlan,
    ObjectSuperlative,
    PersonFeature,
    PersonName,
    PlanAction,
    PlanStep,
    SayToken,
)
from cramspeech.planning_core.plan_response import (
    PlanReason,
    PlanResponse,
    PlanResult,
    RobotSituation,
)
from cramspeech.planning_core.world import (
    ObjectNode,
    WorldGraph,
)


# %% serialization
class NestedTupleJSONSerializer(SubclassJSONSerializer):
    """
    Writes every field of a frozen dataclass to JSON and reads back the tuples inside
    its tuple fields, which JSON keeps as lists.
    """

    def to_json(self, **kwargs: Any) -> dict[str, Any]:
        """
        Differs from :meth:`SubclassJSONSerializer.to_json` in writing every field.
        """
        return DataclassJSONSerializer.to_json(instance=self, **kwargs)

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        """
        :param data: The fields as :meth:`to_json` writes them.
        :return: The instance, with tuples inside its tuple fields.
        """
        instance = DataclassJSONSerializer.from_json(data=data, clazz=cls, **kwargs)
        field_names = {dataclass_field.name for dataclass_field in fields(instance)}
        return replace(
            instance,
            **{
                name: tuple(
                    tuple(item) if isinstance(item, list) else item for item in value
                )
                for name, value in vars(instance).items()
                if name in field_names and isinstance(value, tuple)
            },
        )


# %% goals
@dataclass(frozen=True, kw_only=True)
class GoalAtom(ABC):
    """
    One fact about a state that an instruction asks for.
    """

    @abstractmethod
    def is_reached(self, *, state: SymbolicState) -> bool:
        """
        :param state: One moment of an episode.
        :return: Whether the fact holds in that moment.
        """

    @classproperty
    def is_lasting(cls) -> bool:
        """
        Whether the fact is about the household, so that it has to hold still when the
        robot is done with everything the sentence asks for.
        """
        return False

    def overlaps(self, *, other: GoalAtom) -> bool:
        """
        :param other: A fact that another command asks for.
        :return: Whether the robot could reach both facts by doing one thing once.
        """
        return type(self) is type(other) and all(
            mine is None
            or theirs is None
            or (
                not mine.isdisjoint(theirs)
                if isinstance(mine, frozenset)
                else mine == theirs
            )
            for mine, theirs in zip(vars(self).values(), vars(other).values())
        )

    def without_hidden_people(self) -> Self:
        """
        :return: The fact as a planner may know it, which names nobody that the
            instruction only describes.
        """
        return self

    @staticmethod
    def drop_hidden_people(*, names: frozenset[str]) -> frozenset[str]:
        """
        :param names: The real people who count and the one the instruction assumes.
        :return: The assumed person alone, or everybody if the instruction names them.
        """
        assumed_names = frozenset(
            name for name in names if not isinstance(name, GuestName)
        )
        return assumed_names or names

    def minimum_remaining_steps(self, *, state: SymbolicState) -> int:
        """
        :param state: One moment of an episode.
        :return: The fewest steps after which the fact can hold, which never exceeds
            the steps that really are needed.
        """
        return 0 if self.is_reached(state=state) else 1

    @staticmethod
    def is_any_object_at(
        *,
        state: SymbolicState,
        object_identifiers: frozenset[str],
        location_identifiers: frozenset[str],
    ) -> bool:
        """
        :param state: One moment of an episode.
        :param object_identifiers: The objects that count.
        :param location_identifiers: The places, or the names of the people who were
            given the object, that count.
        :return: Whether one of the objects really is at one of the locations.
        """
        return any(
            state.object_places[identifier].location_identifier in location_identifiers
            for identifier in object_identifiers
            if identifier in state.object_places
        )


@dataclass(frozen=True, kw_only=True)
class PeopleGoal(GoalAtom, ABC):
    """
    One of some people is part of the fact.
    """

    person_names: frozenset[str]
    """
    The people who count.
    """

    def without_hidden_people(self) -> Self:
        return replace(
            self, person_names=self.drop_hidden_people(names=self.person_names)
        )


@dataclass(frozen=True, kw_only=True)
class RobotAtGoal(GoalAtom):
    """
    The robot ends at one of the targets or beside one of them.
    """

    target_identifiers: frozenset[str]
    """
    The locations, or the names of the people, that count.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return (
            state.robot_location in self.target_identifiers
            or state.person_beside_robot in self.target_identifiers
        )


@dataclass(frozen=True, kw_only=True)
class EntityFoundGoal(GoalAtom):
    """
    A search of the plan went to one of the entities.
    """

    entity_identifiers: frozenset[str]
    """
    The identifiers of the objects, or the names of the people, that count.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return any(
            discovery.found_identifiers[0] in self.entity_identifiers
            for discovery in state.discovered_objects | state.discovered_people
        )


@dataclass(frozen=True, kw_only=True)
class ObjectMovedGoal(GoalAtom, ABC):
    """
    One of the objects ends up somewhere other than where the robot found it, which
    takes the robot at least a pick up and a release.
    """

    object_identifiers: frozenset[str]
    """
    The objects that count.
    """

    @classproperty
    def is_lasting(cls) -> bool:
        return True

    def minimum_remaining_steps(self, *, state: SymbolicState) -> int:
        """
        Differs from :meth:`GoalAtom.minimum_remaining_steps` in counting the pick up
        unless the robot holds one of the objects.
        """
        if self.is_reached(state=state):
            return 0
        return 1 if state.held_object_identifier in self.object_identifiers else 2


@dataclass(frozen=True, kw_only=True)
class ObjectPlacedGoal(ObjectMovedGoal):
    """
    One of the objects rests on one of the places.
    """

    place_identifiers: frozenset[str]
    """
    The places that count.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return self.is_any_object_at(
            state=state,
            object_identifiers=self.object_identifiers,
            location_identifiers=self.place_identifiers,
        )


@dataclass(frozen=True, kw_only=True)
class ObjectDeliveredGoal(ObjectMovedGoal, PeopleGoal):
    """
    One of the objects was given to one of the people.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return self.is_any_object_at(
            state=state,
            object_identifiers=self.object_identifiers,
            location_identifiers=self.person_names,
        )


@dataclass(frozen=True, kw_only=True)
class ContainerStateGoal(GoalAtom):
    """
    A container stands open or closed.
    """

    container_identifier: str
    """
    The place that opens.
    """

    is_open: bool
    """
    Whether the container has to stand open.
    """

    @classproperty
    def is_lasting(cls) -> bool:
        return True

    def is_reached(self, *, state: SymbolicState) -> bool:
        return (self.container_identifier in state.open_containers) == self.is_open


@dataclass(frozen=True, kw_only=True)
class SpeechDeliveredGoal(GoalAtom):
    """
    The robot said one of the texts to one of the listeners.
    """

    texts: frozenset[str]
    """
    The words or tokens that count, with the result in place of :attr:`SayToken.RESULT`.
    """

    listener_names: frozenset[str]
    """
    The people who count.
    """

    def without_hidden_people(self) -> Self:
        return replace(
            self, listener_names=self.drop_hidden_people(names=self.listener_names)
        )

    def is_reached(self, *, state: SymbolicState) -> bool:
        return any(
            record.listener_name in self.listener_names and record.text in self.texts
            for record in state.speech_log
        )


@dataclass(frozen=True, kw_only=True)
class FeatureFoundOutGoal(PeopleGoal):
    """
    The robot found out a feature of one of the people.
    """

    feature: PersonFeature
    """
    The feature.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return any(
            record.person_name in self.person_names and record.feature is self.feature
            for record in state.found_out_log
        )


@dataclass(frozen=True, kw_only=True)
class QuestionAnsweredGoal(PeopleGoal):
    """
    The robot answered the question of one of the people.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return not self.person_names.isdisjoint(state.answered_people)


@dataclass(frozen=True, kw_only=True)
class QuestionAskedGoal(GoalAtom):
    """
    The robot asked the operator a question, whose answer the next plan needs.
    """

    question: str
    """
    The question.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return self.question in state.asked_questions


@dataclass(frozen=True, kw_only=True)
class PersonEscortedGoal(PeopleGoal):
    """
    The robot followed or guided one of the people.
    """

    action: PlanAction
    """
    Whether the robot follows or guides.
    """

    destination_identifiers: frozenset[str] | None = None
    """
    Where the escort has to end, or none if any destination counts.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return any(
            record.person_name in self.person_names
            and record.action is self.action
            and (
                self.destination_identifiers is None
                or record.destination in self.destination_identifiers
            )
            for record in state.escort_log
        )


@dataclass(frozen=True, kw_only=True, order=True)
class CountRequest:
    """
    What a command asks the robot to count, and where. The planner counts nowhere else,
    since the map cannot tell it what a count will be.
    """

    location_identifier: str
    """
    The room or place where the robot counts.
    """

    words: str
    """
    The words for the objects or the description of the people to count.
    """


@dataclass(frozen=True, kw_only=True, order=True)
class ComparisonRequest:
    """
    What a command asks the robot to compare, and where. The planner compares nowhere
    else, since the map cannot tell it which object will win.
    """

    location_identifier: str
    """
    The room or place where the robot compares.
    """

    words: str
    """
    The words for the objects to compare.
    """

    superlative: ObjectSuperlative
    """
    The property the winning object has the most or the least of.
    """


@dataclass(frozen=True, kw_only=True)
class CommandVocabulary:
    """
    The words and places the instruction gives for one command, which are all a planner
    may name besides the operator and :attr:`SayToken.RESULT`.
    """

    location_identifiers: frozenset[str] = frozenset()
    """
    The rooms and places the command mentions.
    """

    object_names: frozenset[str] = frozenset()
    """
    The identifiers the map shows, or the words, for the objects the command mentions.
    """

    person_names: frozenset[str] = frozenset()
    """
    The names or descriptions of the people the command mentions.
    """

    features: frozenset[PersonFeature] = frozenset()
    """
    The features of people the command asks for.
    """

    object_counts: frozenset[CountRequest] = frozenset()
    """
    The objects the command asks to count.
    """

    people_counts: frozenset[CountRequest] = frozenset()
    """
    The people the command asks to count.
    """

    object_comparisons: frozenset[ComparisonRequest] = frozenset()
    """
    The objects the command asks to compare.
    """

    texts: frozenset[str] = frozenset()
    """
    The literal texts the command asks the robot to say.
    """

    def union(self, *, other: CommandVocabulary) -> CommandVocabulary:
        """
        :param other: More words and places of the same command.
        :return: Everything either vocabulary allows.
        """
        return CommandVocabulary(
            location_identifiers=self.location_identifiers | other.location_identifiers,
            object_names=self.object_names | other.object_names,
            person_names=self.person_names | other.person_names,
            features=self.features | other.features,
            object_counts=self.object_counts | other.object_counts,
            people_counts=self.people_counts | other.people_counts,
            object_comparisons=self.object_comparisons | other.object_comparisons,
            texts=self.texts | other.texts,
        )


@dataclass(frozen=True, kw_only=True)
class CommandGoal(NestedTupleJSONSerializer):
    """
    What one command asks for, in one or two stages that have to be reached in order.

    A planner learns the world only from the map and from the entities this goal
    assumes. Its atoms list the real identifiers and the assumed ones, and a speech atom
    lists :attr:`SayToken.RESULT` for a result, so no truth ever holds an assumption.
    """

    stages: tuple[tuple[GoalAtom, ...], ...]
    """
    The facts of each stage, which hold together in one moment.
    """

    is_last_stage_afterwards: bool = False
    """
    Whether the last stage has to be reached after the earlier ones, so that a moment
    in which it already holds reaches none of them.
    """

    assumed_objects: tuple[ObjectNode, ...] = ()
    """
    The objects the instruction describes that the map does not show, with placeholder
    identifiers, the place they are at and whether a container hides them.
    """

    assumed_people: tuple[PersonState, ...] = ()
    """
    The people the instruction describes, with a placeholder name unless it names them
    and only the described attributes set.
    """

    vocabulary: CommandVocabulary = field(default_factory=CommandVocabulary)
    """
    What a planner may name in the steps of this command.
    """

    earlier_attempts: tuple[CommandGoal, ...] = ()
    """
    What the robot tries first, in order, because it does not know enough yet: to reach
    the goal where the object turns out not to be, or to ask the operator.
    """

    first_part: CommandGoal | None = None
    """
    What the sentence asks for before it in the same command, which the robot finishes
    before it starts with the rest, or none if the command has one part.
    """

    @property
    def parts(self) -> tuple[CommandGoal, ...]:
        """
        The parts of the command in the order the robot does them.
        """
        return (*(() if self.first_part is None else self.first_part.parts), self)

    @property
    def asks_question(self) -> bool:
        """
        Whether the goal is only to ask the operator, so that a plan ends with it.
        """
        return any(
            isinstance(atom, QuestionAskedGoal)
            for stage in self.stages
            for atom in stage
        )

    @classproperty
    def maximum_stage_count(cls) -> int:
        """
        The most stages one command has.
        """
        return 2

    def __post_init__(self) -> None:
        """
        :raises GoalSizeOutOfRange: If the command has no stage or too many.
        """
        if not 1 <= len(self.stages) <= self.maximum_stage_count:
            raise GoalSizeOutOfRange(
                goal_name=type(self).__name__,
                size=len(self.stages),
                maximum_size=self.maximum_stage_count,
            )

    def add_assumptions(self, *, state: SymbolicState) -> SymbolicState:
        """
        :param state: One moment of a planner.
        :return: The moment with the assumed objects and people in the belief, which is
            all a planner reads. It forgets whom an earlier command described.
        """
        locations = frozenset(
            ObjectLocation(
                object_identifier=item.identifier,
                location_identifier=item.place_identifier,
                is_enclosed=item.is_enclosed,
            )
            for item in self.assumed_objects
        )
        return replace(
            state,
            believed_object_locations=state.believed_object_locations | locations,
            believed_people=(
                *(
                    person
                    for person in state.believed_people
                    if isinstance(person.name, (GuestName, PersonName))
                ),
                *self.assumed_people,
            ),
        )

    def without_hidden_people(self) -> CommandGoal:
        """
        :return: The goal as a planner may know it, which names nobody that the
            instruction only describes.
        """
        return replace(
            self,
            stages=tuple(
                tuple(atom.without_hidden_people() for atom in stage)
                for stage in self.stages
            ),
        )

    def has_finished_fact(self, *, state: SymbolicState) -> bool:
        """
        :param state: The moment before the robot starts with the last part.
        :return: Whether the household is already as the last part asks in some respect,
            not counting what the first part changed for good.
        """
        kept = () if self.first_part is None else self.first_part.stages[-1]
        return any(
            atom.is_lasting and atom not in kept and atom.is_reached(state=state)
            for atom in self.stages[-1]
        )

    def append_part(self, *, part: CommandGoal) -> CommandGoal:
        """
        :param part: What the sentence asks for next, which has one part.
        :return: The goal of the command that asks for this first and then for the part,
            and in the end still for what this one changes in the household.
        """
        *earlier_stages, last_stage = part.stages
        lasting = tuple(atom for atom in self.stages[-1] if atom.is_lasting)
        return replace(
            part,
            stages=(*earlier_stages, (*last_stage, *lasting)),
            first_part=self,
        )

    def merge_with(self, *, other: CommandGoal) -> CommandGoal | None:
        """
        :param other: What the sentence asks for besides this one.
        :return: The goal to do both in whichever order is shortest, or none if one of
            them has an order of its own, the robot could do both by doing one thing
            once, or the words for a person of one also fit a person of the other.
        """
        if len(self.stages) > 1 or len(other.stages) > 1:
            return None
        [facts], [other_facts] = self.stages, other.stages
        if (
            any(isinstance(atom, RobotAtGoal) for atom in (*facts, *other_facts))
            or any(
                atom.overlaps(other=other_atom)
                for atom in facts
                for other_atom in other_facts
            )
            or self.has_person_described_by(other=other)
            or other.has_person_described_by(other=self)
        ):
            return None
        return CommandGoal(
            stages=((*facts, *other_facts),),
            assumed_objects=(*self.assumed_objects, *other.assumed_objects),
            assumed_people=(*self.assumed_people, *other.assumed_people),
            vocabulary=self.vocabulary.union(other=other.vocabulary),
        )

    def has_person_described_by(self, *, other: CommandGoal) -> bool:
        """
        :param other: The goal of another command.
        :return: Whether the words with which the other command describes a person also
            fit a person of this one, so that a search could find either. A name fits
            only one person.
        """
        return any(
            words != person.name and words.casefold() in person.spoken_names
            for person in self.assumed_people
            for words in other.vocabulary.person_names
        )

    @staticmethod
    def is_stage_reached(*, stage: tuple[GoalAtom, ...], state: SymbolicState) -> bool:
        """
        :param stage: The facts of one stage.
        :param state: One moment of an episode.
        :return: Whether every fact holds in that moment.
        """
        return all(atom.is_reached(state=state) for atom in stage)

    def is_reached_by(self, *, states: tuple[SymbolicState, ...]) -> bool:
        """
        :param states: The moment before the first step of the command, then the moment
            after each step.
        :return: Whether the first part was finished before the rest began, and then the
            first stage of two held at some moment and the last stage holds in the final
            moment, which comes after every other.
        """
        if self.first_part is not None:
            finished_count = self.first_part.count_states_until_reached(states=states)
            if finished_count is None or self.is_object_moved_early(
                states=states[:finished_count]
            ):
                return False
            states = states[finished_count - 1 :]
        states = tuple(state.drop_deeds_until(moment=states[0]) for state in states)
        return any(
            self.are_earlier_stages_reached(state=state) for state in states
        ) and self.is_stage_reached(stage=self.stages[-1], state=states[-1])

    def count_states_until_reached(
        self, *, states: tuple[SymbolicState, ...]
    ) -> int | None:
        """
        :param states: The moments :meth:`is_reached_by` takes.
        :return: How many moments pass until the goal is reached for the first time, that
            one included, or none if it never is.
        """
        return next(
            (
                count
                for count in range(1, len(states) + 1)
                if self.is_reached_by(states=states[:count])
            ),
            None,
        )

    def is_object_moved_early(self, *, states: tuple[SymbolicState, ...]) -> bool:
        """
        :param states: The moments until the first part was finished, that one included.
        :return: Whether the robot moved an object of the last part to its goal before it
            finished the first part.
        """
        return any(
            isinstance(atom, ObjectMovedGoal)
            and atom not in self.first_part.stages[-1]
            and not atom.is_reached(state=states[0])
            and any(atom.is_reached(state=state) for state in states[:-1])
            for atom in self.stages[-1]
        )

    def are_earlier_stages_reached(self, *, state: SymbolicState) -> bool:
        """
        :param state: One moment of an episode.
        :return: Whether every stage before the last holds in that moment, and the last
            one not yet if it has to come afterwards.
        """
        *earlier_stages, last_stage = self.stages
        if self.is_last_stage_afterwards and self.is_stage_reached(
            stage=last_stage, state=state
        ):
            return False
        return all(
            self.is_stage_reached(stage=stage, state=state) for stage in earlier_stages
        )


@dataclass(frozen=True, kw_only=True)
class InstructionGoal:
    """
    What a whole spoken instruction asks for, one goal per command.
    """

    commands: tuple[CommandGoal, ...]
    """
    The goals of the commands in the order they are spoken.
    """

    def __post_init__(self) -> None:
        """
        :raises GoalSizeOutOfRange: If the instruction has no command or too many.
        """
        if not 1 <= len(self.commands) <= InstructionPlan.maximum_command_count:
            raise GoalSizeOutOfRange(
                goal_name=type(self).__name__,
                size=len(self.commands),
                maximum_size=InstructionPlan.maximum_command_count,
            )

    @property
    def kept_open_container_identifiers(self) -> frozenset[str]:
        """
        The containers some goal asks to stand open.
        """
        return frozenset(
            atom.container_identifier
            for command in self.commands
            for part in command.parts
            for stage in part.stages
            for atom in stage
            if isinstance(atom, ContainerStateGoal) and atom.is_open
        )

    def count_reached_commands(
        self, *, command_states: Sequence[tuple[SymbolicState, ...]]
    ) -> int:
        """
        :param command_states: For each command a plan finished, in order, the moments
            :meth:`CommandGoal.is_reached_by` takes.
        :return: How many of them reached their goal.
        """
        return sum(
            command.is_reached_by(states=states)
            for command, states in zip(self.commands, command_states)
        )


# %% verification
@dataclass(frozen=True, kw_only=True)
class VerificationReport(ABC):
    """
    What running a plan text against an instruction goal showed.
    """


@dataclass(frozen=True, kw_only=True)
class UnreadablePlan(VerificationReport):
    """
    The text is no plan of the plan language.
    """

    error: PlanLanguageError
    """
    Why the text cannot be read.
    """


@dataclass(frozen=True, kw_only=True)
class FailedStep(VerificationReport):
    """
    A step cannot run.
    """

    step_index: int
    """
    The position of the step among all steps of the plan, from zero.
    """

    failure: FailureKind
    """
    Why the step cannot run.
    """

    reached_command_share: float = 0.0
    """
    The share of all commands that the plan finished before the step and whose goal it
    reached.
    """


@dataclass(frozen=True, kw_only=True)
class ContainersLeftOpen(VerificationReport):
    """
    Every step runs, but the plan opened containers and left them open without being
    asked to.
    """

    container_identifiers: frozenset[str]
    """
    The containers that stand open at the end.
    """


@dataclass(frozen=True, kw_only=True)
class CompletedPlan(VerificationReport):
    """
    Every step runs and the plan leaves no container open.
    """

    step_count: int
    """
    The number of steps of the plan.
    """

    reached_command_count: int
    """
    The number of commands whose goal the plan reaches.
    """

    command_count: int
    """
    The number of commands the instruction has.
    """

    @property
    def is_goal_reached(self) -> bool:
        """
        Whether the plan reaches the goal of every command.
        """
        return self.reached_command_count == self.command_count


@dataclass(kw_only=True)
class PlanExecution:
    """
    Runs the plans of one instruction on the truth of a world, one after another, each
    going on where the one before stopped.
    """

    world_graph: WorldGraph
    """
    The world the plans run in.
    """

    goal: InstructionGoal
    """
    What the instruction asks for.
    """

    state: SymbolicState
    """
    The present moment, first the one before the first plan.
    """

    operator_answer: str = ""
    """
    What the operator says to a question.
    """

    finished_states: list[tuple[SymbolicState, ...]] = field(default_factory=list)
    """
    For each command that ran to its end, in order, the moment before its first step and
    the moment after each step.
    """

    unfinished_states: tuple[SymbolicState, ...] = ()
    """
    The same moments of the command at which the last plan stopped.
    """

    failed_step: FailedStep | None = None
    """
    The step at which the last plan failed, or none if it did not fail.
    """

    step_count: int = 0
    """
    How many steps ran so far.
    """

    initially_open_containers: frozenset[str] = field(init=False)
    """
    The containers that stood open before the first plan.
    """

    def __post_init__(self) -> None:
        self.initially_open_containers = self.state.open_containers

    @cached_property
    def engine(self) -> ActionTransitionEngine:
        """
        Runs the steps of a plan on what is really there.
        """
        return ActionTransitionEngine(
            world_graph=self.world_graph, oracle=TruthOracle()
        )

    @property
    def left_open_containers(self) -> frozenset[str]:
        """
        The containers the unfinished command opened.
        """
        if not self.unfinished_states:
            return frozenset()
        return self.state.open_containers - self.unfinished_states[0].open_containers

    def run_plan(
        self, *, plan: InstructionPlan, allowed_identifiers: frozenset[str]
    ) -> PlanResponse:
        """
        :param plan: The plan to run, whose first command goes on with the unfinished one.
        :param allowed_identifiers: The identifiers the plan may name, the operator
            included.
        :return: Whether every step ran, or the step that failed, or the answer to the
            question at which the plan stopped.
        """
        self.failed_step = None
        step_index = 0
        for command in plan.commands:
            self.unfinished_states = self.unfinished_states or (self.state,)
            for step in command.steps:
                outcome = self.engine.apply_step(
                    state=self.state, step=step, allowed_identifiers=allowed_identifiers
                )
                if isinstance(outcome, FailureKind):
                    self.failed_step = FailedStep(
                        step_index=step_index,
                        failure=outcome,
                        reached_command_share=self.goal.count_reached_commands(
                            command_states=self.finished_states
                        )
                        / len(self.goal.commands),
                    )
                    response = self.describe_failure(step=step)
                    self.learn_from_failure(step=step)
                    return response
                self.state = replace(
                    outcome,
                    searched_containers=outcome.searched_containers
                    | outcome.open_containers,
                )
                self.unfinished_states = (*self.unfinished_states, self.state)
                self.step_count += 1
                step_index += 1
                if isinstance(step, AskStep):
                    return PlanResponse(
                        result=PlanResult.ANSWERED,
                        step=step_index,
                        situation=self.situation,
                        answer=self.operator_answer,
                    )
            self.finished_states.append(self.unfinished_states)
            self.unfinished_states = ()
            self.state = self.state.drop_deeds_until(moment=self.state)
        return PlanResponse(result=PlanResult.DONE)

    def describe_failure(self, *, step: PlanStep) -> PlanResponse:
        """
        :param step: The step that failed.
        :return: The answer to the plan of the step.
        """
        state = self.state
        return PlanResponse(
            result=PlanResult.FAILED,
            step=self.failed_step.step_index + 1,
            reasons=(
                PlanReason(
                    code=self.failed_step.failure,
                    about=self.failed_step.failure.find_subject(state=state, step=step),
                ),
            ),
            situation=self.situation,
        )

    @property
    def situation(self) -> RobotSituation:
        """
        Where the last plan left the robot.
        """
        held = self.state.held_object_identifier
        return RobotSituation(
            robot_location=self.state.robot_location,
            held_objects=() if held is None else (held,),
            open_containers=tuple(sorted(self.state.open_containers)),
        )

    def learn_from_failure(self, *, step: PlanStep) -> None:
        """
        Puts what the open containers hold on the map, and takes off what the robot
        looked for in vain where it stands.

        :param step: The step that failed.
        """
        missing_objects = (
            {
                self.state.believed_object_places[item.identifier]
                for item in ActionTransitionEngine(
                    world_graph=self.world_graph, oracle=BeliefOracle()
                ).perceive_objects(state=self.state, words=step.item_name)
            }
            if isinstance(step, FindObjectStep)
            else set()
        )
        self.state = replace(
            self.state,
            believed_object_locations=self.state.believed_object_locations
            - missing_objects
            | {
                location
                for location in self.state.object_locations
                if location.is_enclosed and self.state.is_reachable(location=location)
            },
        )

    def report(self) -> VerificationReport:
        """
        :return: The step at which the last plan failed, or the containers all plans left
            open without being asked to, or how many command goals they reached.
        """
        if self.failed_step is not None:
            return self.failed_step
        left_open = (
            self.state.open_containers
            - self.initially_open_containers
            - self.goal.kept_open_container_identifiers
        )
        if left_open:
            return ContainersLeftOpen(container_identifiers=left_open)
        return CompletedPlan(
            step_count=self.step_count,
            reached_command_count=self.goal.count_reached_commands(
                command_states=self.finished_states
            ),
            command_count=len(self.goal.commands),
        )


@dataclass(kw_only=True)
class PlanVerifier:
    """
    Runs plan texts on the truth of a world and checks them against goals.
    """

    world_graph: WorldGraph
    """
    The world the plans run in.
    """

    def verify_plan(
        self,
        *,
        plan_text: str,
        goal: InstructionGoal,
        state: SymbolicState,
        allowed_identifiers: frozenset[str],
    ) -> VerificationReport:
        """
        :param plan_text: Command plans separated by a blank line.
        :param goal: What the instruction asks for.
        :param state: The moment before the first step.
        :param allowed_identifiers: The identifiers the plan may name, the operator
            included.
        :return: The first thing that goes wrong, or how many command goals the plan
            reaches.
        """
        plan = InstructionPlan.read_python_text(text=plan_text)
        if isinstance(plan, PlanLanguageError):
            return UnreadablePlan(error=plan)
        execution = PlanExecution(world_graph=self.world_graph, goal=goal, state=state)
        execution.run_plan(plan=plan, allowed_identifiers=allowed_identifiers)
        return execution.report()


# %% search
@dataclass(frozen=True, kw_only=True)
class SearchNode:
    """
    One place of the search: a moment and whether the earlier stage of the command was
    reached on the way to it.
    """

    state: SymbolicState
    """
    The moment.
    """

    is_earlier_stage_reached: bool
    """
    Whether the moment or one before it on the path reached the earlier stage, which is
    true from the start if the command has none.
    """


@dataclass(frozen=True, kw_only=True, order=True)
class SearchEntry:
    """
    A node waiting to be expanded, which sorts by the estimate of the cost of the whole
    plan through it, then by the cost so far, then by when it was queued.
    """

    estimated_total_cost: int
    """
    The cost so far plus the fewest steps that remain at least.
    """

    cost_so_far: int
    """
    The number of steps from the start to the node.
    """

    insertion_index: int
    """
    How many entries were queued before this one.
    """

    node: SearchNode = field(compare=False)
    """
    The node to expand.
    """

    steps: tuple[PlanStep, ...] = field(compare=False)
    """
    The steps from the start to the node.
    """


@dataclass(frozen=True, kw_only=True)
class CommandSearchResult:
    """
    The shortest plan for one command.
    """

    plan: CommandPlan
    """
    The steps of the command.
    """

    final_state: SymbolicState
    """
    The moment after the last step.
    """


@dataclass(kw_only=True)
class CommandSearch:
    """
    Searches for the shortest plan of one command from a moment, one step costing one.
    """

    goal: CommandGoal
    """
    What the command asks for.
    """

    engine: ActionTransitionEngine
    """
    Runs the steps on what the planner believes.
    """

    start_state: SymbolicState
    """
    The moment before the first step.
    """

    allowed_identifiers: frozenset[str]
    """
    The identifiers the plan may name, the operator included.
    """

    kept_open_identifiers: frozenset[str]
    """
    The containers the instruction asks to stand open at the end.
    """

    left_open_identifiers: frozenset[str] = frozenset()
    """
    The containers an earlier plan opened for the command and left open when it stopped.
    """

    maximum_expanded_states: int
    """
    How many nodes the search expands before it gives up.
    """

    @cached_property
    def location_identifiers(self) -> tuple[str, ...]:
        """
        The locations the command mentions and the containers to close, in a fixed order.
        """
        return tuple(
            sorted(
                self.goal.vocabulary.location_identifiers | self.left_open_identifiers
            )
        )

    @cached_property
    def object_names(self) -> tuple[str, ...]:
        """
        The objects the command mentions, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.object_names))

    @cached_property
    def object_counts(self) -> tuple[CountRequest, ...]:
        """
        The objects the command asks to count, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.object_counts))

    @cached_property
    def people_counts(self) -> tuple[CountRequest, ...]:
        """
        The people the command asks to count, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.people_counts))

    @cached_property
    def object_comparisons(self) -> tuple[ComparisonRequest, ...]:
        """
        The objects the command asks to compare, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.object_comparisons))

    @cached_property
    def described_person_names(self) -> tuple[str, ...]:
        """
        The people the command mentions, in a fixed order. Only they are looked for and
        asked, since the belief answers a question about anyone with a result.
        """
        return tuple(sorted(self.goal.vocabulary.person_names))

    @cached_property
    def person_names(self) -> tuple[str, ...]:
        """
        The people the command mentions and the operator, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.person_names | {PersonName.OPERATOR}))

    @cached_property
    def features(self) -> tuple[PersonFeature, ...]:
        """
        The features the command asks for, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.features))

    @cached_property
    def texts(self) -> tuple[str, ...]:
        """
        The texts the command mentions and the result, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.texts | {SayToken.RESULT}))

    @cached_property
    def goal_atoms(self) -> tuple[GoalAtom, ...]:
        """
        The facts of every stage of the command. Steps that act on people, such as
        following or answering, are tried only if one of them asks for it, so that a
        plan never moves or addresses a person for a shortcut.
        """
        return tuple(atom for stage in self.goal.stages for atom in stage)

    @cached_property
    def questions(self) -> tuple[str, ...]:
        """
        The questions the command asks the operator.
        """
        return tuple(
            atom.question
            for atom in self.goal_atoms
            if isinstance(atom, QuestionAskedGoal)
        )

    def escort_goals(self, *, action: PlanAction) -> tuple[PersonEscortedGoal, ...]:
        """
        :param action: Whether to follow or to guide.
        :return: Whom the command asks to escort that way, and where to.
        """
        return tuple(
            atom
            for atom in self.goal_atoms
            if isinstance(atom, PersonEscortedGoal) and atom.action is action
        )

    def find_objects_to_move(
        self, *, goal_type: type[ObjectMovedGoal]
    ) -> frozenset[str]:
        """
        :param goal_type: Whether to give the objects to someone or to put them
            somewhere.
        :return: The objects the command asks to do that with.
        """
        return frozenset(
            identifier
            for atom in self.goal_atoms
            if isinstance(atom, goal_type)
            for identifier in atom.object_identifiers
        )

    @cached_property
    def objects_to_give(self) -> frozenset[str]:
        """
        The objects the command asks to give to someone, the only ones a plan gives.
        """
        return self.find_objects_to_move(goal_type=ObjectDeliveredGoal)

    @cached_property
    def objects_to_place(self) -> frozenset[str]:
        """
        The objects the command asks to put somewhere. Any other object is only in the
        way, and goes on an open surface that the robot did not reach by going to a
        person, since the map does not tell where people are.
        """
        return self.find_objects_to_move(goal_type=ObjectPlacedGoal)

    @cached_property
    def answers_questions(self) -> bool:
        """
        Whether the command asks to answer a question.
        """
        return any(isinstance(atom, QuestionAnsweredGoal) for atom in self.goal_atoms)

    def reachable_person_names(self, *, state: SymbolicState) -> list[str]:
        """
        :param state: The moment before a step.
        :return: The people the command mentions and the operator who stand where the
            robot stands, in a fixed order.
        """
        return [
            person
            for person in self.person_names
            if not isinstance(
                self.engine.reach_person(state=state, words=person), FailureKind
            )
        ]

    def candidate_steps(self, *, state: SymbolicState) -> Iterator[PlanStep]:
        """
        :param state: The moment before the step.
        :return: The steps the vocabulary of the command allows whose preconditions on
            the hand, the location and the people around do not rule them out, in a
            fixed order.
        """
        for definition in ActionDefinition.definitions_by_step_type.values():
            yield from definition.propose_candidates(state=state, search=self)

    def containers_to_close(self, *, state: SymbolicState) -> frozenset[str]:
        """
        :param state: One moment of the search.
        :return: The containers the command opened that the instruction does not keep
            open.
        """
        return (
            state.open_containers
            - (self.start_state.open_containers - self.left_open_identifiers)
            - self.kept_open_identifiers
        )

    def is_goal(self, *, node: SearchNode) -> bool:
        """
        :param node: A node of the search.
        :return: Whether the command is done at the node, with every container it
            opened closed again unless the instruction keeps it open.
        """
        return (
            node.is_earlier_stage_reached
            and self.goal.is_stage_reached(stage=self.goal.stages[-1], state=node.state)
            and not self.containers_to_close(state=node.state)
        )

    def estimate_remaining_steps(self, *, node: SearchNode) -> int:
        """
        :param node: A node of the search.
        :return: The fewest steps that remain at least, which never exceeds the steps
            that really are needed.
        """
        pending_stages = (
            self.goal.stages[-1:] if node.is_earlier_stage_reached else self.goal.stages
        )
        return max(
            [
                len(self.containers_to_close(state=node.state)),
                *(
                    atom.minimum_remaining_steps(state=node.state)
                    for stage in pending_stages
                    for atom in stage
                ),
            ]
        )

    def find_plan(self) -> CommandSearchResult | None:
        """
        :return: The shortest plan, or none if the queue runs empty or the search
            expands more nodes than it may.
        """
        start = SearchNode(
            state=self.start_state,
            is_earlier_stage_reached=self.goal.are_earlier_stages_reached(
                state=self.start_state
            ),
        )
        queue = [
            SearchEntry(
                estimated_total_cost=self.estimate_remaining_steps(node=start),
                cost_so_far=0,
                insertion_index=0,
                node=start,
                steps=(),
            )
        ]
        cheapest_cost = {start: 0}
        queued_count = 1
        expanded_count = 0
        while queue and expanded_count < self.maximum_expanded_states:
            entry = heappop(queue)
            if entry.cost_so_far > cheapest_cost[entry.node]:
                continue
            if self.is_goal(node=entry.node):
                return CommandSearchResult(
                    plan=CommandPlan(steps=entry.steps),
                    final_state=entry.node.state,
                )
            expanded_count += 1
            for step in self.candidate_steps(state=entry.node.state):
                outcome = self.engine.apply_step(
                    state=entry.node.state,
                    step=step,
                    allowed_identifiers=self.allowed_identifiers,
                )
                if isinstance(outcome, FailureKind):
                    continue
                successor = SearchNode(
                    state=outcome,
                    is_earlier_stage_reached=entry.node.is_earlier_stage_reached
                    or self.goal.are_earlier_stages_reached(state=outcome),
                )
                cost = entry.cost_so_far + 1
                if cheapest_cost.get(successor, cost + 1) <= cost:
                    continue
                cheapest_cost[successor] = cost
                heappush(
                    queue,
                    SearchEntry(
                        estimated_total_cost=cost
                        + self.estimate_remaining_steps(node=successor),
                        cost_so_far=cost,
                        insertion_index=queued_count,
                        node=successor,
                        steps=(*entry.steps, step),
                    ),
                )
                queued_count += 1
        return None


@dataclass(frozen=True, kw_only=True)
class FollowUpPlan:
    """
    The plan that goes on where an earlier one stopped.
    """

    response: PlanResponse
    """
    How the earlier plan ended.
    """

    state: SymbolicState
    """
    The moment in which the earlier plan ended.
    """

    plan: InstructionPlan
    """
    The plan for what the instruction still asks for.
    """


@dataclass(frozen=True, kw_only=True)
class PlanSequence:
    """
    The plans that together reach the goal of an instruction.
    """

    first_plan: InstructionPlan
    """
    The plan the robot starts with.
    """

    follow_ups: tuple[FollowUpPlan, ...] = ()
    """
    The plans after it, in order.
    """


@dataclass(kw_only=True)
class AStarPlanner:
    """
    Finds the shortest plan for each command of an instruction while knowing only the
    map and what the instruction describes.
    """

    world_graph: WorldGraph
    """
    The world of the episode, of which the planner uses the map.
    """

    maximum_expanded_states: int = 20000
    """
    How many nodes the search of one command expands before it gives up.
    """

    def plan_instruction(
        self,
        *,
        goal: InstructionGoal,
        state: SymbolicState,
        allowed_identifiers: frozenset[str],
        left_open_identifiers: frozenset[str] = frozenset(),
    ) -> InstructionPlan | None:
        """
        :param goal: What the instruction asks for.
        :param state: The moment before the first step, of which only the belief is
            used.
        :param allowed_identifiers: The identifiers the plan may name, the operator
            included.
        :param left_open_identifiers: The containers the first command has to close
            because an earlier plan left them open.
        :return: The shortest plan of each part of each command, each starting where the
            one before ended, or none if some part has no plan within the limit or
            asks for something that is already done.
        """
        current = state
        assumed_objects: tuple[ObjectNode, ...] = ()
        command_plans = []
        for command in goal.commands:
            steps: tuple[PlanStep, ...] = ()
            for part in command.parts:
                if part.has_finished_fact(state=current):
                    return None
                assumed_objects = (*assumed_objects, *part.assumed_objects)
                result = CommandSearch(
                    goal=part.without_hidden_people(),
                    engine=ActionTransitionEngine(
                        world_graph=replace(
                            self.world_graph,
                            objects=(*self.world_graph.objects, *assumed_objects),
                        ),
                        oracle=BeliefOracle(),
                    ),
                    start_state=part.add_assumptions(state=current),
                    allowed_identifiers=allowed_identifiers,
                    kept_open_identifiers=goal.kept_open_container_identifiers,
                    left_open_identifiers=(
                        frozenset() if command_plans or steps else left_open_identifiers
                    ),
                    maximum_expanded_states=self.maximum_expanded_states,
                ).find_plan()
                if result is None or not result.plan.steps:
                    return None
                steps += result.plan.steps
                current = result.final_state.drop_deeds_until(moment=result.final_state)
            command_plans.append(CommandPlan(steps=steps))
        return InstructionPlan(commands=tuple(command_plans))

    def plan_until_done(
        self,
        *,
        goal: InstructionGoal,
        state: SymbolicState,
        allowed_identifiers: frozenset[str],
        operator_answer: str,
    ) -> PlanSequence | None:
        """
        :param goal: What the instruction asks for.
        :param state: The moment before the first step.
        :param allowed_identifiers: The identifiers the plans may name, the operator
            included.
        :param operator_answer: What the operator says to a question.
        :return: The plan of the first attempt of every command, then after each attempt
            that failed or asked the plan for the next one, or none if some attempt has
            no plan or the truth does not accept the last plan.
        """
        execution = PlanExecution(
            world_graph=self.world_graph,
            goal=goal,
            state=state,
            operator_answer=operator_answer,
        )
        pending_attempts = [
            [*command.earlier_attempts, command] for command in goal.commands
        ]
        first_plan: InstructionPlan | None = None
        follow_ups: list[FollowUpPlan] = []
        response = PlanResponse(result=PlanResult.POSSIBLE)
        while response.result is not PlanResult.DONE:
            finished_count = len(goal.commands) - len(pending_attempts)
            newly_finished_count = len(execution.finished_states) - finished_count
            pending_attempts = pending_attempts[newly_finished_count:]
            if first_plan is not None:
                pending_attempts[0].pop(0)
            if not pending_attempts[0]:
                return None
            plan = self.plan_instruction(
                goal=InstructionGoal(
                    commands=self.commands_until_question(
                        commands=[attempts[0] for attempts in pending_attempts]
                    )
                ),
                state=execution.state,
                allowed_identifiers=allowed_identifiers,
                left_open_identifiers=execution.left_open_containers,
            )
            if plan is None:
                return None
            if first_plan is None:
                first_plan = plan
            else:
                follow_ups.append(
                    FollowUpPlan(response=response, state=execution.state, plan=plan)
                )
            response = execution.run_plan(
                plan=plan, allowed_identifiers=allowed_identifiers
            )
        report = execution.report()
        if not isinstance(report, CompletedPlan) or not report.is_goal_reached:
            return None
        return PlanSequence(first_plan=first_plan, follow_ups=tuple(follow_ups))

    @staticmethod
    def commands_until_question(
        *, commands: Sequence[CommandGoal]
    ) -> tuple[CommandGoal, ...]:
        """
        :param commands: The goals of the commands that are left, in order.
        :return: Those up to the first that only asks the operator, since a plan ends
            there.
        """
        for index, command in enumerate(commands):
            if command.asks_question:
                return tuple(commands[: index + 1])
        return tuple(commands)
