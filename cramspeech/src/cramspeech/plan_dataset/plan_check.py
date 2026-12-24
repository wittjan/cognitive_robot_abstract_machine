"""
Checks a plan against what the robot knows, before the robot moves.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from cramspeech.plan_dataset.actions import ActionTransitionEngine
from cramspeech.plan_dataset.simulation import (
    BeliefOracle,
    FailureKind,
    GuestName,
    ObjectLocation,
    PersonState,
    SymbolicState,
)
from cramspeech.planning_core.plan_language import (
    FindObjectStep,
    InstructionPlan,
    NavigateToPersonStep,
    PlanKeyword,
    PlanStep,
)
from cramspeech.planning_core.plan_response import (
    PlanReason,
    PlanResponse,
    PlanResult,
)
from cramspeech.planning_core.world import ObjectNode, PlaceCapability, WorldGraph


@dataclass(kw_only=True)
class PlanChecker:
    """
    Follows one plan on the map.

    An object or person the map lacks where the plan looks for it is assumed to be
    there, so that the later steps are checked as well.
    """

    world_graph: WorldGraph
    """
    The world as the map shows it, to which the checker adds what it assumes.
    """

    state: SymbolicState
    """
    The present moment of the check, first the one before the plan.
    """

    allowed_identifiers: frozenset[str]
    """
    The identifiers the plan may name, the operator included.
    """

    people_somewhere: set[str] = field(default_factory=set)
    """
    The assumed people the plan went to without saying where they are.
    """

    def check_plan(self, *, plan: InstructionPlan) -> PlanResponse:
        """
        :param plan: The plan to check.
        :return: That a step cannot run and why, or else that the robot has to look
            whether something is there, or else that every step can run.
        """
        unseen: list[PlanReason] = []
        first_unseen_step: int | None = None
        steps = [step for command in plan.commands for step in command.steps]
        for step_number, step in enumerate(steps, start=1):
            outcome = self.apply_step(step=step)
            if (
                outcome is FailureKind.OBJECT_NOT_FOUND
                and self.state.robot_location in self.closed_containers
            ):
                outcome = FailureKind.CONTAINER_CLOSED
            if self.is_open_question(failure=outcome, step=step):
                first_unseen_step = first_unseen_step or step_number
                unseen.append(
                    replace(
                        self.give_reason(failure=outcome, step=step),
                        code=FailureKind.NOT_SEEN_YET,
                    )
                )
                self.assume_presence(step=step)
                outcome = self.apply_step(step=step)
            if isinstance(outcome, FailureKind):
                return PlanResponse(
                    result=PlanResult.NOT_POSSIBLE,
                    step=step_number,
                    reasons=(self.give_reason(failure=outcome, step=step),),
                )
            self.state = outcome
        if unseen:
            return PlanResponse(
                result=PlanResult.UNKNOWN,
                step=first_unseen_step,
                reasons=tuple(dict.fromkeys(unseen)),
            )
        return PlanResponse(result=PlanResult.POSSIBLE)

    @property
    def closed_containers(self) -> frozenset[str]:
        """
        The places that open and stand closed at the present moment.
        """
        return (
            frozenset(
                place.identifier
                for place in self.world_graph.places
                if PlaceCapability.OPENABLE in place.capabilities
            )
            - self.state.open_containers
        )

    def apply_step(self, *, step: PlanStep) -> SymbolicState | FailureKind:
        """
        :param step: The next step.
        :return: The moment after it as the map predicts it, or why it cannot run.
        """
        return ActionTransitionEngine(
            world_graph=self.world_graph, oracle=BeliefOracle()
        ).apply_step(
            state=self.state, step=step, allowed_identifiers=self.allowed_identifiers
        )

    def is_open_question(
        self, *, failure: SymbolicState | FailureKind, step: PlanStep
    ) -> bool:
        """
        :param failure: What the map predicts for the step.
        :param step: The next step.
        :return: Whether the step fails only since the map lacks an object or a person
            that may be there, such as someone the operator knows by name.
        """
        person = step.keyword_arguments().get(PlanKeyword.PERSON)
        return (
            failure in (FailureKind.OBJECT_NOT_FOUND, FailureKind.PERSON_NOT_FOUND)
            or (failure is FailureKind.UNKNOWN_ENTITY and person in list(GuestName))
            or (
                failure is FailureKind.WRONG_LOCATION
                and (
                    person in self.people_somewhere
                    or self.may_stand_at(
                        location=step.keyword_arguments().get(PlanKeyword.LOCATION)
                    )
                )
            )
        )

    def may_stand_at(self, *, location: str | None) -> bool:
        """
        :param location: Where a step acts, if it acts at a location.
        :return: Whether the robot went to an assumed object somewhere in the room of
            that place, which may be there.
        """
        place = self.world_graph.places_by_identifier.get(location)
        return (
            place is not None
            and self.state.robot_location == place.room_identifier
            and any(
                item.place_identifier == place.room_identifier
                for item in self.world_graph.objects
            )
        )

    def give_reason(self, *, failure: FailureKind, step: PlanStep) -> PlanReason:
        """
        :param failure: Why the step cannot run or is uncertain.
        :param step: The next step.
        :return: The reason with what it is about.
        """
        return PlanReason(
            code=failure, about=failure.find_subject(state=self.state, step=step)
        )

    def assume_presence(self, *, step: PlanStep) -> None:
        """
        Puts what the step needs where the robot stands.

        :param step: A step that needs something the map lacks.
        """
        if isinstance(step, FindObjectStep):
            self.assume_object(words=step.item_name)
            return
        if PlanKeyword.PERSON not in step.keyword_arguments():
            self.state = replace(
                self.state,
                robot_location=step.keyword_arguments()[PlanKeyword.LOCATION],
            )
            return
        person = step.keyword_arguments()[PlanKeyword.PERSON]
        location = self.state.robot_location
        self.people_somewhere.discard(person)
        if isinstance(step, NavigateToPersonStep):
            self.people_somewhere.add(person)
            location = f"where {person} is"
        self.allowed_identifiers |= {person}
        self.state = replace(
            self.state,
            believed_people=(
                *(
                    other
                    for other in self.state.believed_people
                    if other.name != person
                ),
                PersonState(name=person, location_identifier=location),
            ),
        )

    def assume_object(self, *, words: str) -> None:
        """
        Puts an object where the robot stands.

        :param words: What the plan calls the object.
        """
        location = self.state.robot_location
        assumed_object = ObjectNode(
            identifier=f"assumed {words} at {location}",
            label=words,
            place_identifier=location,
            is_enclosed=location in self.state.open_containers,
        )
        self.world_graph = replace(
            self.world_graph, objects=(*self.world_graph.objects, assumed_object)
        )
        self.state = replace(
            self.state,
            believed_object_locations=self.state.believed_object_locations
            | {
                ObjectLocation(
                    object_identifier=assumed_object.identifier,
                    location_identifier=location,
                    is_enclosed=assumed_object.is_enclosed,
                )
            },
        )
