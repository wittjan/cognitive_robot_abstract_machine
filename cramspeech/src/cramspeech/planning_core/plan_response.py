"""
What CRAM answers to a plan, as one line of JSON.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import Any


# %% vocabulary
class PlanResult(StrEnum):
    """
    How the check or the run of a plan ended.
    """

    POSSIBLE = "possible"
    """
    The check found nothing against the plan.
    """

    NOT_POSSIBLE = "not_possible"
    """
    The check found a step that cannot run, so the robot does not start.
    """

    UNKNOWN = "unknown"
    """
    The check found nothing against the plan, but a step looks for something the robot
    has not seen yet. The robot runs the plan to find out.
    """

    DONE = "done"
    """
    Every step ran.
    """

    FAILED = "failed"
    """
    A step could not run, and the robot stopped there.
    """

    ANSWERED = "answered"
    """
    The robot stopped after it asked a person, who answered.
    """


class PlanResponseKey(StrEnum):
    """
    The keys of the JSON object that answers a plan.
    """

    RESULT = "result"
    """
    The :class:`PlanResult`.
    """

    STEP = "step"
    """
    The number of the step, counted from one over all commands of the plan.
    """

    REASONS = "reasons"
    """
    Why the step cannot run, or what about it is unknown.
    """

    CODE = "code"
    """
    The short name of one reason.
    """

    ABOUT = "about"
    """
    The object, person or location one reason is about.
    """

    NOW = "now"
    """
    The situation in which a plan that stopped left the robot.
    """

    ROBOT_LOCATION = "robot_location"
    """
    Where the robot stands.
    """

    HOLDING = "holding"
    """
    What the robot holds.
    """

    OPEN = "open"
    """
    The places that stand open.
    """

    ANSWER = "answer"
    """
    What the person said.
    """


# %% parts
@dataclass(frozen=True, kw_only=True)
class PlanReason:
    """
    Why a step cannot run, or what about it is unknown.
    """

    code: str
    """
    The short name of the reason, the same words for the same reason every time.
    """

    about: str
    """
    The object, person or location the reason is about.
    """


@dataclass(frozen=True, kw_only=True)
class RobotSituation:
    """
    Where a plan that stopped left the robot, from where the next plan goes on.
    """

    robot_location: str
    """
    Where the robot stands.
    """

    held_objects: tuple[str, ...]
    """
    The objects in its hands.
    """

    open_containers: tuple[str, ...]
    """
    The places that stand open, in alphabetical order.
    """


@dataclass(frozen=True, kw_only=True)
class PlanResponse:
    """
    The answer of CRAM to one plan.
    """

    result: PlanResult
    """
    How the check or the run ended.
    """

    step: int | None = None
    """
    The number of the step the answer is about, counted from one, or none if it is about
    the whole plan.
    """

    reasons: tuple[PlanReason, ...] = ()
    """
    Why the step cannot run, or what about it is unknown.
    """

    situation: RobotSituation | None = None
    """
    Where a plan that stopped left the robot.
    """

    answer: str | None = None
    """
    What the person the robot asked said.
    """

    def to_text(self) -> str:
        """
        :return: The answer as the model reads it, a JSON object in one line with the
            keys of :class:`PlanResponseKey`. A key without a value is left out.
        """
        data: dict[PlanResponseKey, Any] = {PlanResponseKey.RESULT: self.result}
        if self.step is not None:
            data[PlanResponseKey.STEP] = self.step
        if self.reasons:
            data[PlanResponseKey.REASONS] = [
                {PlanResponseKey.CODE: reason.code, PlanResponseKey.ABOUT: reason.about}
                for reason in self.reasons
            ]
        if self.situation is not None:
            data[PlanResponseKey.NOW] = {
                PlanResponseKey.ROBOT_LOCATION: self.situation.robot_location,
                PlanResponseKey.HOLDING: self.situation.held_objects,
                PlanResponseKey.OPEN: self.situation.open_containers,
            }
        if self.answer is not None:
            data[PlanResponseKey.ANSWER] = self.answer
        return json.dumps(data, ensure_ascii=False)
