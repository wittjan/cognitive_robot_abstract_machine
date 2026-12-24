"""
The JSON answers to a plan.
"""

from __future__ import annotations

import json
from typing_extensions import Any

import pytest
from cramspeech.planning_core.plan_response import (
    PlanReason,
    PlanResponse,
    PlanResponseKey,
    PlanResult,
    RobotSituation,
)

REASON = PlanReason(code="object_not_found", about="dresser_1")


@pytest.mark.parametrize(
    ("response", "expected_data"),
    [
        (
            PlanResponse(result=PlanResult.POSSIBLE),
            {PlanResponseKey.RESULT: PlanResult.POSSIBLE},
        ),
        (
            PlanResponse(
                result=PlanResult.FAILED,
                step=3,
                reasons=(REASON,),
                situation=RobotSituation(
                    robot_location="dresser_1",
                    held_objects=(),
                    open_containers=("dresser_1",),
                ),
            ),
            {
                PlanResponseKey.RESULT: PlanResult.FAILED,
                PlanResponseKey.STEP: 3,
                PlanResponseKey.REASONS: [
                    {
                        PlanResponseKey.CODE: REASON.code,
                        PlanResponseKey.ABOUT: REASON.about,
                    }
                ],
                PlanResponseKey.NOW: {
                    PlanResponseKey.ROBOT_LOCATION: "dresser_1",
                    PlanResponseKey.HOLDING: [],
                    PlanResponseKey.OPEN: ["dresser_1"],
                },
            },
        ),
        (
            PlanResponse(result=PlanResult.ANSWERED, step=2, answer="On the desk."),
            {
                PlanResponseKey.RESULT: PlanResult.ANSWERED,
                PlanResponseKey.STEP: 2,
                PlanResponseKey.ANSWER: "On the desk.",
            },
        ),
    ],
)
def test_answer_is_one_line_of_json_without_empty_keys(
    response: PlanResponse, expected_data: dict[PlanResponseKey, Any]
) -> None:
    """
    An answer holds the result and only the keys that say something.
    """
    text = response.to_text()

    assert "\n" not in text
    assert json.loads(text) == expected_data
