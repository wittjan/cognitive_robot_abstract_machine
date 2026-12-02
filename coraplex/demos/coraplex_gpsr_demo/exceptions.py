"""
The errors of the GPSR demo.
"""

from __future__ import annotations

from dataclasses import dataclass

from cramspeech.inference.plan import PlanStep
from krrood.exceptions import DataclassException

# %% performing plan steps


@dataclass(kw_only=True)
class UnsupportedPlanStep(DataclassException):
    """
    A plan holds a step the demonstration cannot perform.
    """

    step: PlanStep
    """
    The step that cannot be performed.
    """

    def error_message(self) -> str:
        return f"The demonstration cannot perform the plan step {self.step}."

    def suggest_correction(self) -> str:
        return (
            "Give an instruction whose plans only say things, find people, and navigate "
            "to, pick up and place on what the kitchen environment names."
        )
