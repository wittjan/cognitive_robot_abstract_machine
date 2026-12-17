#!/usr/bin/env python
"""
Run the SUTURO GPSR demo without sound, with a stored plan instead of the plan model.
"""

from __future__ import annotations

# %% imports
import demo

from dataclasses import dataclass

from cramspeech.planning_core.conversation import (
    InstructionPlanner,
    PlanningConversation,
    PlanTurn,
)
from cramspeech.planning_core.plan_language import InstructionPlan
from cramspeech.planning_core.world import WorldSnapshot


# %% stored plan
@dataclass(kw_only=True)
class StoredPlan(InstructionPlanner):
    """
    Answers every instruction with the same plan.
    """

    calls: list[str]
    """
    The calls of the plan, in order.
    """

    def plan_instruction(
        self, *, instruction: str, snapshot: WorldSnapshot
    ) -> PlanningConversation:
        return PlanningConversation(
            instruction=instruction,
            robot_location=snapshot.robot_location,
            exchanges=(),
            plan_turn=PlanTurn(
                plan=InstructionPlan.read_python_text(text="\n".join(self.calls))
            ),
        )


# %% demonstration
if __name__ == "__main__":
    demo.main(
        instructions=["Bring me the milk from the cooking table."],
        plan_model=StoredPlan(
            calls=[
                'navigate(location="cooking_table_1")',
                'find(object="milk")',
                'pick_up(object="milk")',
                'navigate(person="operator")',
                'give(object="milk", person="operator")',
            ]
        ),
        speaks=False,
    )
