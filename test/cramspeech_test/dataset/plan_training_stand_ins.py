"""
Stand-ins for the language model being fine-tuned, so the scoring and the trainer
callbacks run without a graphics card or a trained model.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field

import torch
from cramspeech.plan_training.plan_scoring import PlanWriter


# %% Plan writing
@dataclass(kw_only=True)
class PlanWriterAnsweringFromScript(PlanWriter):
    """
    Writes the next scripted list of answers at each call, one answer per prompt.
    """

    answers_per_call: list[list[str]]
    """
    The answers of each call, in call order.
    """

    received_prompts: list[list[str]] = field(default_factory=list)
    """
    The prompts of each call, in call order.
    """

    def write_plan_texts(self, *, prompt_texts: list[str]) -> list[str]:
        answers = self.answers_per_call[len(self.received_prompts)]
        self.received_prompts.append(prompt_texts)
        return answers


# %% Model
@dataclass(kw_only=True, eq=False)
class ModelApproachingItsTarget(torch.nn.Module):
    """
    A model with one parameter whose loss, the squared distance of the parameter to the
    target, falls with every small gradient step.
    """

    def __post_init__(self) -> None:
        super().__init__()
        self.position = torch.nn.Parameter(torch.zeros(()))

    def forward(self, *, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        :param target: The value the parameter is trained towards, once per sample.
        :return: The mean squared distance to the target as the loss.
        """
        return {"loss": ((self.position - target) ** 2).mean()}
