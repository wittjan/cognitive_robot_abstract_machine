"""
Writing plans as text and reading them back.
"""

from __future__ import annotations

import pytest
from cramspeech.plan_dataset.exceptions import UnknownPlanStep
from cramspeech.plan_dataset.plan_language import (
    CommandPlan,
    GiveStep,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    PersonName,
    PickUpStep,
    PlanStep,
)


# %% round trip
@pytest.mark.parametrize(
    "step",
    [
        NavigateToLocationStep(location_name="fridge_1"),
        NavigateToPersonStep(person_name=PersonName.OPERATOR),
        PickUpStep(object_name="apple_1"),
        GiveStep(object_name="apple_1", person_name=PersonName.OPERATOR),
    ],
    ids=lambda step: type(step).__name__,
)
def test_a_step_is_read_back_from_its_call(step: PlanStep) -> None:
    """
    The call a step renders is the call that parses to the same step, although two steps
    share an action name.
    """
    assert PlanStep.parse_call(line=step.render_call()) == step


def test_commands_are_separated_by_a_blank_line() -> None:
    """
    An instruction with two commands is written with a blank line between them and read
    back as two command plans.
    """
    plan = InstructionPlan(
        commands=(
            CommandPlan(steps=(NavigateToLocationStep(location_name="fridge_1"),)),
            CommandPlan(steps=(PickUpStep(object_name="apple_1"),)),
        )
    )

    assert InstructionPlan.from_python_text(text=plan.to_python_text()) == plan


def test_a_call_no_step_makes_is_rejected() -> None:
    """
    ``pick_up`` takes an object, so a call that picks up a person is no step.
    """
    with pytest.raises(UnknownPlanStep):
        PlanStep.parse_call(line='pick_up(person="operator")')
