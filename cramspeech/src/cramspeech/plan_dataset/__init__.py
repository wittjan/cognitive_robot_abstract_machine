"""
Generates the dataset that trains the language model to turn spoken instructions into
plans.
"""

from __future__ import annotations

# %% exports
from cramspeech.plan_dataset.procthor_source import MeshlessProcthorWorldSource
from cramspeech.plan_dataset.scene import GeneralPurposeServiceRobotScene

__all__ = [
    "GeneralPurposeServiceRobotScene",
    "MeshlessProcthorWorldSource",
]
