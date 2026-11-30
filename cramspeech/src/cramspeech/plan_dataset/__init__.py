"""
Generates the dataset that trains the language model to turn spoken instructions into
plans.

The exporter is left out of the exports, so that ``python -m
cramspeech.plan_dataset.exporter`` does not find it imported already.
"""

from __future__ import annotations

# %% exports
from cramspeech.plan_dataset.formatting import (
    ChatMessage,
    FormattedEpisode,
    SingleTurnMapPromptFormatter,
)
from cramspeech.plan_dataset.generator import EpisodeGenerator, GeneratedEpisode
from cramspeech.plan_dataset.manifest import DatasetManifest, SplitSummary
from cramspeech.plan_dataset.plan_language import (
    CommandPlan,
    GiveStep,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    PickUpStep,
    PlanStep,
)
from cramspeech.plan_dataset.procthor_source import MeshlessProcthorWorldSource
from cramspeech.plan_dataset.scene import GeneralPurposeServiceRobotScene
from cramspeech.plan_dataset.state import (
    EpisodeContext,
    GeneralPurposeServiceRobotState,
    SituationKind,
    SituationPerturber,
)
from cramspeech.plan_dataset.templates import CommandTemplateRegistry
from cramspeech.plan_dataset.verifier import (
    GoalSpecification,
    PlanVerifier,
    VerificationResult,
)

__all__ = [
    "ChatMessage",
    "CommandPlan",
    "CommandTemplateRegistry",
    "DatasetManifest",
    "EpisodeContext",
    "EpisodeGenerator",
    "FormattedEpisode",
    "GeneralPurposeServiceRobotScene",
    "GeneralPurposeServiceRobotState",
    "GeneratedEpisode",
    "GiveStep",
    "GoalSpecification",
    "InstructionPlan",
    "MeshlessProcthorWorldSource",
    "NavigateToLocationStep",
    "NavigateToPersonStep",
    "PickUpStep",
    "PlanStep",
    "PlanVerifier",
    "SingleTurnMapPromptFormatter",
    "SituationKind",
    "SituationPerturber",
    "SplitSummary",
    "VerificationResult",
]
