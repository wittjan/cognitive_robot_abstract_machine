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
    CloseStep,
    CommandPlan,
    CountObjectsStep,
    CountPeopleStep,
    FindObjectStep,
    FindOutStep,
    FindPersonStep,
    FollowStep,
    GiveStep,
    GuideStep,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    ObjectSuperlative,
    OpenStep,
    PersonFeature,
    PickUpStep,
    PlaceStep,
    PlanAction,
    PlanKeyword,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.plan_dataset.procthor_source import MeshlessProcthorWorldSource
from cramspeech.plan_dataset.scene import GeneralPurposeServiceRobotScene
from cramspeech.plan_dataset.state import (
    Color,
    ClothingItem,
    EpisodeContext,
    GeneralPurposeServiceRobotState,
    PersonGesture,
    PersonPosture,
    PersonState,
    SituationKind,
    SituationPerturber,
)
from cramspeech.plan_dataset.templates import CommandTemplateRegistry
from cramspeech.plan_dataset.verifier import (
    GoalSpecification,
    PlanVerifier,
    VerificationFailureKind,
    VerificationResult,
)

__all__ = [
    "ChatMessage",
    "CloseStep",
    "Color",
    "ClothingItem",
    "CommandPlan",
    "CommandTemplateRegistry",
    "CountObjectsStep",
    "CountPeopleStep",
    "DatasetManifest",
    "EpisodeContext",
    "EpisodeGenerator",
    "FindObjectStep",
    "FindOutStep",
    "FindPersonStep",
    "FollowStep",
    "FormattedEpisode",
    "GeneralPurposeServiceRobotScene",
    "GeneralPurposeServiceRobotState",
    "GeneratedEpisode",
    "GiveStep",
    "GoalSpecification",
    "GuideStep",
    "InstructionPlan",
    "MeshlessProcthorWorldSource",
    "NavigateToLocationStep",
    "NavigateToPersonStep",
    "ObjectSuperlative",
    "OpenStep",
    "PersonFeature",
    "PersonGesture",
    "PersonPosture",
    "PersonState",
    "PickUpStep",
    "PlaceStep",
    "PlanAction",
    "PlanKeyword",
    "PlanStep",
    "PlanVerifier",
    "SayStep",
    "SayToken",
    "SingleTurnMapPromptFormatter",
    "SituationKind",
    "SituationPerturber",
    "SplitSummary",
    "VerificationFailureKind",
    "VerificationResult",
]
