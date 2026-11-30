"""
Checks a plan symbolically: it runs each step on the truth of a map, requires every
precondition, and requires that the plan reached its goals using only what the prompt
revealed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property

from typing_extensions import Callable

from cramspeech.plan_dataset.plan_language import (
    GiveStep,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    PersonName,
    PickUpStep,
    PlanKeyword,
    PlanStep,
)
from cramspeech.plan_dataset.scene import GeneralPurposeServiceRobotScene
from cramspeech.plan_dataset.state import GeneralPurposeServiceRobotState


# %% goals
@dataclass(frozen=True, kw_only=True)
class GoalSpecification:
    """
    A goal met once the plan carries out a step of one kind whose arguments each take
    one of the values the goal accepts.
    """

    action: type[PlanStep]
    """
    The kind of step to carry out.
    """

    accepted_arguments: dict[PlanKeyword, frozenset[str]]
    """
    The values each constrained argument may take. Other arguments may take any value.
    """

    def is_satisfied(self, *, executed_steps: tuple[PlanStep, ...]) -> bool:
        """
        :param executed_steps: The steps a plan carried out.
        :return: Whether one of them is such a step.
        """
        return any(
            type(step) is self.action
            and all(
                step.keyword_arguments()[keyword] in values
                for keyword, values in self.accepted_arguments.items()
            )
            for step in executed_steps
        )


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

    WRONG_LOCATION = "wrong_location"
    """
    The robot is not where a step needs it to be.
    """

    HAND_NOT_EMPTY = "hand_not_empty"
    """
    The robot picks up an object while it holds another.
    """

    NOT_HOLDING_OBJECT = "not_holding_object"
    """
    The robot gives an object it does not hold.
    """

    OBJECT_NOT_FOUND = "object_not_found"
    """
    The robot picks up an object that lies nowhere.
    """

    CONTAINER_CLOSED = "container_closed"
    """
    The robot picks up an object inside a container that is closed.
    """

    GOAL_NOT_SATISFIED = "goal_not_satisfied"
    """
    The plan carries out every step but misses a goal.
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


@dataclass(frozen=True, kw_only=True)
class StepOutcome:
    """
    The state after one step, or why the step could not run.
    """

    state: GeneralPurposeServiceRobotState
    """
    The state after the step, which is the state before it if the step failed.
    """

    failure_kind: VerificationFailureKind | None = None
    """
    Why the step could not run, or none if it ran.
    """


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
        goals: tuple[GoalSpecification, ...],
        revealed_entity_identifiers: frozenset[str],
    ) -> VerificationResult:
        """
        :param plan_text: The plan to verify.
        :param scene: The map the plan runs in.
        :param truth_state: What is true when the plan starts.
        :param goals: What the plan must achieve.
        :param revealed_entity_identifiers: The identifiers the plan may name besides
            the operator.
        :return: Whether every step names only revealed entities, finds its
            preconditions met and the plan meets every goal.
        :raises SyntaxError: If the text is not Python.
        :raises UnknownPlanStep: If a call is no step of the plan language.
        """
        allowed_identifiers = revealed_entity_identifiers | {PersonName.OPERATOR}
        state = truth_state
        executed_steps: list[PlanStep] = []
        for step in InstructionPlan.from_python_text(text=plan_text).steps:
            if not set(step.keyword_arguments().values()) <= allowed_identifiers:
                return self.reject(
                    step=step, failure_kind=VerificationFailureKind.UNREVEALED_ENTITY
                )
            outcome = self.step_handlers[type(step)](
                step=step, scene=scene, state=state
            )
            if outcome.failure_kind is not None:
                return self.reject(step=step, failure_kind=outcome.failure_kind)
            state = outcome.state
            executed_steps.append(step)
        if not all(
            goal.is_satisfied(executed_steps=tuple(executed_steps)) for goal in goals
        ):
            return VerificationResult(
                failure_kind=VerificationFailureKind.GOAL_NOT_SATISFIED,
                failed_step_text=None,
            )
        return VerificationResult(failure_kind=None, failed_step_text=None)

    @staticmethod
    def reject(
        *, step: PlanStep, failure_kind: VerificationFailureKind
    ) -> VerificationResult:
        """
        :param step: The step that failed.
        :param failure_kind: Why it failed.
        :return: The result of a plan that fails at this step.
        """
        return VerificationResult(
            failure_kind=failure_kind, failed_step_text=step.render_call()
        )

    @cached_property
    def step_handlers(self) -> dict[type[PlanStep], Callable[..., StepOutcome]]:
        """
        The method that runs each kind of step.
        """
        return {
            NavigateToLocationStep: self.run_navigate_to_location,
            NavigateToPersonStep: self.run_navigate_to_person,
            PickUpStep: self.run_pick_up,
            GiveStep: self.run_give,
        }

    def run_navigate_to_location(
        self,
        *,
        step: NavigateToLocationStep,
        scene: GeneralPurposeServiceRobotScene,
        state: GeneralPurposeServiceRobotState,
    ) -> StepOutcome:
        """
        :return: The state with the robot at the room or place, if it exists.
        """
        if step.location_name not in scene.location_identifiers:
            return StepOutcome(
                state=state, failure_kind=VerificationFailureKind.UNKNOWN_ENTITY
            )
        return StepOutcome(state=replace(state, robot_location=step.location_name))

    def run_navigate_to_person(
        self,
        *,
        step: NavigateToPersonStep,
        scene: GeneralPurposeServiceRobotScene,
        state: GeneralPurposeServiceRobotState,
    ) -> StepOutcome:
        """
        :return: The state with the robot where the person is, if the person exists.
        """
        locations = {person.name: person.location for person in state.people}
        if step.person_name not in locations:
            return StepOutcome(
                state=state, failure_kind=VerificationFailureKind.UNKNOWN_ENTITY
            )
        return StepOutcome(
            state=replace(state, robot_location=locations[step.person_name])
        )

    def run_pick_up(
        self,
        *,
        step: PickUpStep,
        scene: GeneralPurposeServiceRobotScene,
        state: GeneralPurposeServiceRobotState,
    ) -> StepOutcome:
        """
        :return: The state with the object in the hand, if the hand is empty and the
            robot stands at the place the object lies on.
        """
        if state.held_object is not None:
            return StepOutcome(
                state=state, failure_kind=VerificationFailureKind.HAND_NOT_EMPTY
            )
        if step.object_name not in state.object_locations:
            return StepOutcome(
                state=state, failure_kind=VerificationFailureKind.OBJECT_NOT_FOUND
            )
        place_identifier = state.object_locations[step.object_name]
        if place_identifier != state.robot_location:
            return StepOutcome(
                state=state, failure_kind=VerificationFailureKind.WRONG_LOCATION
            )
        if (
            place_identifier in scene.openable_place_identifiers
            and place_identifier not in state.open_containers
        ):
            return StepOutcome(
                state=state, failure_kind=VerificationFailureKind.CONTAINER_CLOSED
            )
        remaining_objects = {
            identifier: place_identifier
            for identifier, place_identifier in state.object_locations.items()
            if identifier != step.object_name
        }
        return StepOutcome(
            state=replace(
                state, held_object=step.object_name, object_locations=remaining_objects
            )
        )

    def run_give(
        self,
        *,
        step: GiveStep,
        scene: GeneralPurposeServiceRobotScene,
        state: GeneralPurposeServiceRobotState,
    ) -> StepOutcome:
        """
        :return: The state with the object in the person's hands, if the robot holds the
            object and stands where the person is.
        """
        if state.held_object != step.object_name:
            return StepOutcome(
                state=state, failure_kind=VerificationFailureKind.NOT_HOLDING_OBJECT
            )
        locations = {person.name: person.location for person in state.people}
        if step.person_name not in locations:
            return StepOutcome(
                state=state, failure_kind=VerificationFailureKind.UNKNOWN_ENTITY
            )
        if locations[step.person_name] != state.robot_location:
            return StepOutcome(
                state=state, failure_kind=VerificationFailureKind.WRONG_LOCATION
            )
        return StepOutcome(
            state=replace(
                state,
                held_object=None,
                object_locations=state.object_locations
                | {step.object_name: step.person_name},
            )
        )
