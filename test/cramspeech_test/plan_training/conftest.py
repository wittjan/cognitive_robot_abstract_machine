"""
Fixtures that build the records and the maps the fine-tuning tests score plans on.
"""

from __future__ import annotations

import pytest
from cramspeech.plan_dataset.formatting import ChatMessage, ChatRole
from cramspeech.plan_dataset.plan_language import (
    CommandPlan,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    PersonName,
    PickUpStep,
    SayStep,
    SayToken,
)
from cramspeech.plan_training.plan_scoring import TrainingRecord

from ..plan_dataset.conftest import house_context, house_scenes

__all__ = ["house_context", "house_scenes", "four_records"]


# %% records
@pytest.fixture
def four_records() -> list[TrainingRecord]:
    """
    Four records with different instructions and different plans.
    """
    step_by_instruction = {
        "Go to the kitchen.": NavigateToLocationStep(location_name="kitchen_1"),
        "Come to me.": NavigateToPersonStep(person_name=PersonName.OPERATOR),
        "Take the apple.": PickUpStep(object_name="apple_1"),
        "Say hello.": SayStep(text=SayToken.GREETING),
    }
    return [
        TrainingRecord(
            messages=(
                ChatMessage(role=ChatRole.SYSTEM, content="Write the plan."),
                ChatMessage(role=ChatRole.USER, content=f"Instruction: {instruction}"),
                ChatMessage(
                    role=ChatRole.ASSISTANT,
                    content=InstructionPlan(
                        commands=(CommandPlan(steps=(step,)),)
                    ).to_python_text(),
                ),
            )
        )
        for instruction, step in step_by_instruction.items()
    ]
