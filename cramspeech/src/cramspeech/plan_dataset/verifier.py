"""
Checks a plan symbolically: it runs each step on the truth of a map, requires every
precondition, and requires that each command acts only on what the prompt revealed and
the command names.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property

from krrood.patterns.classproperty import classproperty
from typing_extensions import Callable

from cramspeech.plan_dataset.plan_language import (
    CloseStep,
    CountObjectsStep,
    CountPeopleStep,
    FindObjectStep,
    FindOutStep,
    FindPersonStep,
    FollowStep,
    GiveStep,
    GuideStep,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    OpenStep,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanKeyword,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.plan_dataset.scene import GeneralPurposeServiceRobotScene, SceneObject
from cramspeech.plan_dataset.state import GeneralPurposeServiceRobotState, PersonState


# %% results
class VerificationFailureKind(StrEnum):
    """
    The ways a plan fails verification.
    """

    UNREVEALED_ENTITY = "unrevealed_entity"
    """
    A step names an identifier the prompt did not show.
    """

    UNKNOWN_ENTITY = "unknown_entity"
    """
    A step names a room, place or person that does not exist.
    """

    NOT_OPENABLE = "not_openable"
    """
    The robot opens or closes a place that is not an openable container.
    """

    WRONG_LOCATION = "wrong_location"
    """
    The robot is not where a step needs it to be.
    """

    HAND_NOT_EMPTY = "hand_not_empty"
    """
    The robot picks up an object or opens a container while holding another object.
    """

    NOT_HOLDING_OBJECT = "not_holding_object"
    """
    The robot places or gives an object it does not hold.
    """

    OBJECT_NOT_FOUND = "object_not_found"
    """
    The robot searches for or picks up an object that is absent.
    """

    PERSON_NOT_FOUND = "person_not_found"
    """
    The robot searches for or inspects a person or attribute that is absent.
    """

    CONTAINER_ALREADY_OPEN = "container_already_open"
    """
    The robot opens a container that is already open.
    """

    CONTAINER_CLOSED = "container_closed"
    """
    The robot accesses or closes a container that is closed.
    """

    CONTAINER_LEFT_OPEN = "container_left_open"
    """
    The plan leaves a container open, other than by a command that ends with opening it.
    """

    MISSING_RESULT = "missing_result"
    """
    The robot speaks ``<result>`` before a count or find-out step produced one.
    """

    OBJECT_NOT_DISCOVERED = "object_not_discovered"
    """
    The robot acts on an object phrase without first finding or seeing it.
    """

    OBJECT_MAPPED_ELSEWHERE = "object_mapped_elsewhere"
    """
    The robot picks up an object by its identifier where neither the map nor the plan
    itself put it, so it could only know the object is there by chance.
    """

    PERSON_NOT_DISCOVERED = "person_not_discovered"
    """
    The robot acts on a person phrase without first finding or knowing the person.
    """

    UNNAMED_ENTITY = "unnamed_entity"
    """
    A step acts on, or the robot observes at, an entity its command does not name.
    """

    NO_LISTENER = "no_listener"
    """
    The robot speaks while no person stands beside it.
    """


@dataclass(frozen=True, kw_only=True)
class VerificationResult:
    """
    The outcome of verifying a plan.
    """

    failure_kind: VerificationFailureKind | None
    """
    Why the plan failed, or none if it verified.
    """

    failed_step_text: str | None
    """
    The call that failed, or none if the plan failed no step or verified.
    """

    @property
    def is_verified(self) -> bool:
        """
        Whether the plan verified.
        """
        return self.failure_kind is None


# %% execution
@dataclass(kw_only=True)
class PlanExecution:
    """
    The steps of one plan run so far on the truth of a map, with what the robot learned
    on the way.
    """

    scene: GeneralPurposeServiceRobotScene
    """
    The map the plan runs in.
    """

    state: GeneralPurposeServiceRobotState
    """
    What is true after the steps run so far.
    """

    allowed_identifiers: frozenset[str]
    """
    The identifiers the plan may name: the revealed ones and the operator.
    """

    named_identifiers: frozenset[str] = frozenset()
    """
    The identifiers of the rooms, places, objects and people the running command
    names, the operator only if the command addresses them.
    """

    believed_object_locations: dict[str, str]
    """
    Where the robot believes each object it knows by identifier lies: the place the map
    shows, or the place the plan put it.
    """

    discovered_objects: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """
    The objects each search found, keyed by its words in lower case.
    """

    discovered_people: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """
    The names of the people each search found, keyed by its words in lower case.
    """

    held_object_aliases: frozenset[str] = frozenset()
    """
    The words and the identifier the plan used for the held object, in lower case.
    """

    placed_objects: dict[str, str] = field(default_factory=dict)
    """
    The object the plan last put down or handed over under each of its words.
    """

    person_beside_robot: str | None = None
    """
    The name of the person beside the robot, or none.
    """

    def run(self, *, step: PlanStep) -> VerificationFailureKind | None:
        """
        :param step: The next step of the plan.
        :return: Why the step cannot run, or none if it ran on entities its command
            names.
        """
        if self.names_unrevealed_entity(step=step):
            return VerificationFailureKind.UNREVEALED_ENTITY
        if (
            isinstance(step, self.observing_steps)
            and self.state.robot_location not in self.named_identifiers
        ):
            return VerificationFailureKind.UNNAMED_ENTITY
        resolved = self.step_runners[type(step)](step=step)
        if isinstance(resolved, VerificationFailureKind):
            return resolved
        if any(
            value not in self.named_identifiers
            for keyword, value in resolved.keyword_arguments().items()
            if keyword in self.entity_keywords
            and not isinstance(step, self.counting_steps)
        ):
            return VerificationFailureKind.UNNAMED_ENTITY
        return None

    @classproperty
    def observing_steps(cls) -> tuple[type[PlanStep], ...]:
        """
        The steps that look at what is where the robot stands.
        """
        return (FindObjectStep, FindPersonStep, CountObjectsStep, CountPeopleStep)

    @classproperty
    def counting_steps(cls) -> tuple[type[PlanStep], ...]:
        """
        The steps whose arguments stay words, since they name no single entity.
        """
        return (CountObjectsStep, CountPeopleStep)

    @classproperty
    def entity_keywords(cls) -> frozenset[PlanKeyword]:
        """
        The keywords whose resolved values are identifiers of entities.
        """
        return frozenset(
            (
                PlanKeyword.OBJECT,
                PlanKeyword.PERSON,
                PlanKeyword.LOCATION,
                PlanKeyword.DESTINATION,
            )
        )

    @cached_property
    def truth_identifiers(self) -> frozenset[str]:
        """
        Every identifier of the truth in lower case: locations, objects and people.
        """
        return frozenset(
            identifier.casefold()
            for identifier in (
                *self.scene.location_identifiers,
                *self.scene.objects_by_identifier,
                *(person.name for person in self.state.people),
            )
        )

    def names_unrevealed_entity(self, *, step: PlanStep) -> bool:
        """
        :param step: The step about to run.
        :return: Whether it names a location the prompt did not reveal, or an object or a
            person by an identifier of the truth the prompt did not reveal.
        """
        arguments = step.keyword_arguments()
        allowed = {identifier.casefold() for identifier in self.allowed_identifiers}
        return any(
            arguments[keyword] not in self.allowed_identifiers
            for keyword in (PlanKeyword.LOCATION, PlanKeyword.DESTINATION)
            if keyword in arguments
        ) or any(
            arguments[keyword].casefold() in self.truth_identifiers - allowed
            for keyword in (PlanKeyword.OBJECT, PlanKeyword.PERSON)
            if keyword in arguments
        )

    @cached_property
    def step_runners(
        self,
    ) -> dict[type[PlanStep], Callable[..., PlanStep | VerificationFailureKind]]:
        """
        The method that runs each kind of step and returns it with its words resolved to
        identifiers, or why it cannot run.
        """
        return {
            NavigateToLocationStep: self.navigate_to_location,
            NavigateToPersonStep: self.navigate_to_person,
            OpenStep: self.change_container,
            CloseStep: self.change_container,
            FindObjectStep: self.find_object,
            FindPersonStep: self.find_person,
            PickUpStep: self.pick_up,
            PlaceStep: self.hand_over,
            GiveStep: self.hand_over,
            CountObjectsStep: self.count_objects,
            CountPeopleStep: self.count_people,
            FindOutStep: self.find_out,
            SayStep: self.say,
            FollowStep: self.escort,
            GuideStep: self.escort,
        }

    def move_robot(self, *, location: str, person_beside_robot: str | None) -> None:
        """
        :param location: Where the robot is now.
        :param person_beside_robot: Who stands beside it now, or none.
        """
        self.state = replace(self.state, robot_location=location)
        self.person_beside_robot = person_beside_robot

    # %% resolving words
    def resolve_object(
        self, *, argument: str, prefer_held: bool
    ) -> str | VerificationFailureKind:
        """
        :param argument: The identifier or words a step names an object by.
        :param prefer_held: Whether the step acts on the held object.
        :return: The identifier of the object, or why the plan cannot know it.
        """
        key = argument.casefold()
        if (
            prefer_held
            and self.state.held_object is not None
            and key in self.held_object_aliases
        ):
            return self.state.held_object
        candidates = self.discovered_objects.get(key, ())
        if candidates and not prefer_held:
            at_robot = [
                candidate
                for candidate in candidates
                if self.state.object_locations.get(candidate)
                == self.state.robot_location
            ]
            if self.placed_objects.get(key) in at_robot:
                return self.placed_objects[key]
            if at_robot:
                return at_robot[0]
        if candidates:
            return candidates[0]
        if argument in self.allowed_identifiers:
            return argument
        return VerificationFailureKind.OBJECT_NOT_DISCOVERED

    def resolve_person(self, *, argument: str) -> PersonState | VerificationFailureKind:
        """
        :param argument: The name or words a step names a person by.
        :return: The person, or why the plan cannot know them.
        """
        people = {person.name: person for person in self.state.people}
        names = self.discovered_people.get(argument.casefold(), ())
        if names:
            return next(
                (people[name] for name in names if name in people),
                VerificationFailureKind.UNKNOWN_ENTITY,
            )
        if argument in self.allowed_identifiers and argument in people:
            return people[argument]
        if argument in self.allowed_identifiers and argument.casefold() not in {
            name.casefold() for name in people
        }:
            return VerificationFailureKind.UNKNOWN_ENTITY
        return VerificationFailureKind.PERSON_NOT_DISCOVERED

    def match_objects(self, *, words: str) -> tuple[SceneObject, ...] | None:
        """
        :param words: Spoken words for objects.
        :return: The objects the robot sees that fit the words, or none if it stands at
            a closed container.
        """
        location = self.state.robot_location
        if (
            location in self.scene.openable_place_identifiers
            and location not in self.state.open_containers
        ):
            return None
        return tuple(
            scene_object
            for scene_object in self.state.objects_seen(scene=self.scene)
            if scene_object.matches_words(words=words)
        )

    def match_people(self, *, words: str) -> tuple[PersonState, ...]:
        """
        :param words: A name or a description of people.
        :return: The people the robot sees that fit the words.
        """
        return tuple(
            person
            for person in self.state.people_seen(scene=self.scene)
            if person.matches_descriptor(descriptor=words)
        )

    # %% steps
    def navigate_to_location(
        self, *, step: NavigateToLocationStep
    ) -> PlanStep | VerificationFailureKind:
        """
        Moves the robot to a known location, where nobody stands beside it.

        :param step: The step to run.
        :return: The step with its words resolved to identifiers, or why it cannot run.
        """
        if step.location_name not in self.scene.location_identifiers:
            return VerificationFailureKind.UNKNOWN_ENTITY
        self.move_robot(location=step.location_name, person_beside_robot=None)
        return step

    def navigate_to_person(
        self, *, step: NavigateToPersonStep
    ) -> PlanStep | VerificationFailureKind:
        """
        Moves the robot to the person the words name, who then stands beside it.

        :param step: The step to run.
        :return: The step with its words resolved to identifiers, or why it cannot run.
        """
        person = self.resolve_person(argument=step.person_name)
        if isinstance(person, VerificationFailureKind):
            return person
        self.move_robot(location=person.location, person_beside_robot=person.name)
        return replace(step, person_name=person.name)

    def change_container(
        self, *, step: OpenStep | CloseStep
    ) -> PlanStep | VerificationFailureKind:
        """
        Opens or closes the openable place the robot stands at, with an empty hand to
        open it.

        :param step: The step to run.
        :return: The step with its words resolved to identifiers, or why it cannot run.
        """
        location = step.location_name
        state = self.state
        opens = isinstance(step, OpenStep)
        if location not in self.scene.location_identifiers:
            return VerificationFailureKind.UNKNOWN_ENTITY
        if location not in self.scene.openable_place_identifiers:
            return VerificationFailureKind.NOT_OPENABLE
        if location != state.robot_location:
            return VerificationFailureKind.WRONG_LOCATION
        if opens and state.held_object is not None:
            return VerificationFailureKind.HAND_NOT_EMPTY
        if opens and location in state.open_containers:
            return VerificationFailureKind.CONTAINER_ALREADY_OPEN
        if not opens and location not in state.open_containers:
            return VerificationFailureKind.CONTAINER_CLOSED
        self.state = replace(
            state,
            open_containers=(
                state.open_containers | {location}
                if opens
                else state.open_containers - {location}
            ),
        )
        self.person_beside_robot = None
        return step

    def find_object(
        self, *, step: FindObjectStep
    ) -> PlanStep | VerificationFailureKind:
        """
        Binds the words to the objects the robot sees for them and moves it to the
        first. A superlative search leaves that object's label as the result.

        :param step: The step to run.
        :return: The step with its words resolved to identifiers, or why it cannot run.
        """
        matches = self.match_objects(words=step.object_name)
        if matches is None:
            return VerificationFailureKind.CONTAINER_CLOSED
        if not matches:
            return VerificationFailureKind.OBJECT_NOT_FOUND
        identifiers = tuple(match.identifier for match in matches)
        self.discovered_objects[step.object_name.casefold()] = identifiers
        if step.superlative is not None:
            self.state = replace(self.state, last_action_result=matches[0].label)
        self.move_robot(
            location=self.state.object_locations[identifiers[0]],
            person_beside_robot=None,
        )
        return replace(step, object_name=identifiers[0])

    def find_person(
        self, *, step: FindPersonStep
    ) -> PlanStep | VerificationFailureKind:
        """
        Binds the words to the people the robot sees for them and moves it to the first,
        who stays beside it unless they walk to another room once met.

        :param step: The step to run.
        :return: The step with its words resolved to identifiers, or why it cannot run.
        """
        matches = self.match_people(words=step.person_descriptor)
        if not matches:
            return VerificationFailureKind.PERSON_NOT_FOUND
        found = matches[0]
        self.discovered_people[step.person_descriptor.casefold()] = tuple(
            person.name for person in matches
        )
        self.move_robot(
            location=found.location,
            person_beside_robot=(
                found.name if found.location_after_meeting is None else None
            ),
        )
        if found.location_after_meeting is not None:
            self.move_person(name=found.name, location=found.location_after_meeting)
        return replace(step, person_descriptor=found.name)

    def move_person(self, *, name: str, location: str) -> None:
        """
        :param name: The name of a person.
        :param location: Where the person is now, from where they stay.
        """
        self.state = replace(
            self.state,
            people=tuple(
                (
                    replace(person, location=location, location_after_meeting=None)
                    if person.name == name
                    else person
                )
                for person in self.state.people
            ),
        )

    def pick_up(self, *, step: PickUpStep) -> PlanStep | VerificationFailureKind:
        """
        Takes the object the words name into the empty hand, from the open place the
        robot stands at, if a search found it or the map puts it there.

        :param step: The step to run.
        :return: The step with its words resolved to identifiers, or why it cannot run.
        """
        state = self.state
        if state.held_object is not None:
            return VerificationFailureKind.HAND_NOT_EMPTY
        identifier = self.resolve_object(argument=step.object_name, prefer_held=False)
        if isinstance(identifier, VerificationFailureKind):
            return identifier
        if identifier not in state.object_locations:
            return VerificationFailureKind.OBJECT_NOT_FOUND
        place = state.object_locations[identifier]
        if place != state.robot_location:
            return VerificationFailureKind.WRONG_LOCATION
        if (
            place in self.scene.openable_place_identifiers
            and place not in state.open_containers
        ):
            return VerificationFailureKind.CONTAINER_CLOSED
        if (
            step.object_name.casefold() not in self.discovered_objects
            and self.believed_object_locations.get(identifier) != place
        ):
            return VerificationFailureKind.OBJECT_MAPPED_ELSEWHERE
        self.state = replace(
            state,
            held_object=identifier,
            object_locations={
                other: other_place
                for other, other_place in state.object_locations.items()
                if other != identifier
            },
        )
        self.held_object_aliases = frozenset(
            {step.object_name.casefold(), identifier.casefold()}
        )
        self.person_beside_robot = None
        return replace(step, object_name=identifier)

    def hand_over(
        self, *, step: PlaceStep | GiveStep
    ) -> PlanStep | VerificationFailureKind:
        """
        Puts the held object down at the place the robot stands at, or gives it to the
        person there, and empties the hand.

        :param step: The step to run.
        :return: The step with its words resolved to identifiers, or why it cannot run.
        """
        state = self.state
        identifier = self.resolve_object(argument=step.object_name, prefer_held=True)
        if isinstance(identifier, VerificationFailureKind):
            return identifier
        if state.held_object != identifier:
            return VerificationFailureKind.NOT_HOLDING_OBJECT
        if isinstance(step, GiveStep):
            receiver = self.resolve_person(argument=step.person_name)
            if isinstance(receiver, VerificationFailureKind):
                return receiver
            if receiver.location != state.robot_location:
                return VerificationFailureKind.WRONG_LOCATION
            destination, person_beside_robot = receiver.name, receiver.name
            resolved: PlanStep = replace(
                step, object_name=identifier, person_name=receiver.name
            )
        else:
            failure = self.check_placement(location=step.location_name)
            if failure is not None:
                return failure
            destination, person_beside_robot = step.location_name, None
            self.believed_object_locations[identifier] = destination
            resolved = replace(step, object_name=identifier)
        self.placed_objects |= {alias: identifier for alias in self.held_object_aliases}
        self.state = replace(
            state,
            held_object=None,
            object_locations=state.object_locations | {identifier: destination},
        )
        self.held_object_aliases = frozenset()
        self.person_beside_robot = person_beside_robot
        return resolved

    def check_placement(self, *, location: str) -> VerificationFailureKind | None:
        """
        :param location: Where the held object is put.
        :return: Why it cannot be put there, or none.
        """
        if location not in self.scene.location_identifiers:
            return VerificationFailureKind.UNKNOWN_ENTITY
        if location != self.state.robot_location:
            return VerificationFailureKind.WRONG_LOCATION
        if (
            location in self.scene.openable_place_identifiers
            and location not in self.state.open_containers
        ):
            return VerificationFailureKind.CONTAINER_CLOSED
        return None

    def count_objects(
        self, *, step: CountObjectsStep
    ) -> PlanStep | VerificationFailureKind:
        """
        Leaves the number of objects the robot sees for the words as the result.

        :param step: The step to run.
        :return: The step with its words resolved to identifiers, or why it cannot run.
        """
        matches = self.match_objects(words=step.object_name)
        if matches is None:
            return VerificationFailureKind.CONTAINER_CLOSED
        self.state = replace(self.state, last_action_result=str(len(matches)))
        return step

    def count_people(
        self, *, step: CountPeopleStep
    ) -> PlanStep | VerificationFailureKind:
        """
        Leaves the number of people the robot sees for the words as the result.

        :param step: The step to run.
        :return: The step with its words resolved to identifiers, or why it cannot run.
        """
        matches = self.match_people(words=step.person_descriptor)
        self.state = replace(self.state, last_action_result=str(len(matches)))
        return step

    def find_out(self, *, step: FindOutStep) -> PlanStep | VerificationFailureKind:
        """
        Leaves the asked feature of a person where the robot stands as the result,
        and that person beside the robot.

        :param step: The step to run.
        :return: The step with its words resolved to identifiers, or why it cannot run.
        """
        person = self.resolve_person(argument=step.person_name)
        if isinstance(person, VerificationFailureKind):
            return person
        if person.location != self.state.robot_location:
            return VerificationFailureKind.WRONG_LOCATION
        feature = person.describe_feature(feature=step.feature)
        if feature is None:
            return VerificationFailureKind.PERSON_NOT_FOUND
        self.state = replace(self.state, last_action_result=feature)
        self.person_beside_robot = person.name
        return replace(step, person_name=person.name)

    def say(self, *, step: SayStep) -> PlanStep | VerificationFailureKind:
        """
        Speaks to the person beside the robot. Saying the result needs one from an
        earlier step and uses it up.

        :param step: The step to run.
        :return: The step with its words resolved to identifiers, or why it cannot run.
        """
        if self.person_beside_robot is None:
            return VerificationFailureKind.NO_LISTENER
        if step.text != SayToken.RESULT:
            return step
        if self.state.last_action_result is None:
            return VerificationFailureKind.MISSING_RESULT
        self.state = replace(self.state, last_action_result=None)
        return step

    def escort(
        self, *, step: FollowStep | GuideStep
    ) -> PlanStep | VerificationFailureKind:
        """
        Follows or guides a person where the robot stands, to the destination if the
        step names one, and leaves that person beside the robot.

        :param step: The step to run.
        :return: The step with its words resolved to identifiers, or why it cannot run.
        """
        person = self.resolve_person(argument=step.person_name)
        if isinstance(person, VerificationFailureKind):
            return person
        if person.location != self.state.robot_location:
            return VerificationFailureKind.WRONG_LOCATION
        if step.destination is not None:
            if step.destination not in self.scene.location_identifiers:
                return VerificationFailureKind.UNKNOWN_ENTITY
            self.move_person(name=person.name, location=step.destination)
            self.state = replace(self.state, robot_location=step.destination)
        self.person_beside_robot = person.name
        return replace(step, person_name=person.name)


# %% verifier
@dataclass(kw_only=True)
class PlanVerifier:
    """
    Runs plans on the truth of a map.
    """

    def verify_plan(
        self,
        *,
        plan_text: str,
        scene: GeneralPurposeServiceRobotScene,
        truth_state: GeneralPurposeServiceRobotState,
        map_state: GeneralPurposeServiceRobotState,
        revealed_entity_identifiers: frozenset[str],
        named_entity_identifiers: tuple[frozenset[str], ...],
    ) -> VerificationResult:
        """
        :param plan_text: The plan to verify.
        :param scene: The map the plan runs in.
        :param truth_state: What is true when the plan starts.
        :param map_state: What the map of the prompt shows when the plan starts.
        :param revealed_entity_identifiers: The identifiers the plan may name besides
            the operator.
        :param named_entity_identifiers: The identifiers each command of the
            instruction names, in the order of the plan's commands.
        :return: Whether every step names only revealed or discovered entities, meets
            its preconditions and acts only on what its command names, and whether the
            plan closes the containers it opens.
        :raises MalformedPlanStatement: If a line is no call of the plan language.
        :raises UnknownPlanStep: If a call is no step of the plan language.
        """
        execution = PlanExecution(
            scene=scene,
            state=truth_state,
            allowed_identifiers=revealed_entity_identifiers | {PersonName.OPERATOR},
            believed_object_locations=dict(map_state.object_locations),
        )
        plan = InstructionPlan.from_python_text(text=plan_text)
        kept_open = set()
        for command, named in zip(plan.commands, named_entity_identifiers, strict=True):
            execution.named_identifiers = named
            for step in command.steps:
                failure_kind = execution.run(step=step)
                if failure_kind is not None:
                    return VerificationResult(
                        failure_kind=failure_kind, failed_step_text=step.render_call()
                    )
            if isinstance(command.steps[-1], OpenStep):
                kept_open.add(command.steps[-1].location_name)
        if execution.state.open_containers - truth_state.open_containers - kept_open:
            return VerificationResult(
                failure_kind=VerificationFailureKind.CONTAINER_LEFT_OPEN,
                failed_step_text=None,
            )
        return VerificationResult(failure_kind=None, failed_step_text=None)
