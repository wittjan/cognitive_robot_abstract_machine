"""
Scores the plans a language model writes for the records of the plan dataset, and hands
that score to the trainer at every evaluation, so that it picks the best checkpoint and
stops early by plan accuracy.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from transformers import (
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from typing_extensions import Any

from cramspeech.plan_dataset.exceptions import PlanLanguageError
from cramspeech.plan_dataset.formatting import ChatMessage, ChatRecordKey, ChatRole
from cramspeech.plan_dataset.plan_language import InstructionPlan


# %% records
@dataclass(frozen=True, kw_only=True)
class TrainingRecord:
    """
    One chat of the plan dataset: the system prompt, the user's turn and the plan.
    """

    messages: tuple[ChatMessage, ...]
    """
    The messages in the order the language model reads them.
    """

    @classmethod
    def from_json(cls, *, payload: dict[str, list[dict[str, str]]]) -> TrainingRecord:
        """
        :param payload: One record as the dataset exporter writes it.
        :return: The record.
        """
        return cls(
            messages=tuple(
                ChatMessage.from_json(payload=message)
                for message in payload[ChatRecordKey.MESSAGES]
            )
        )

    @classmethod
    def read_json_lines(cls, *, path: Path) -> list[TrainingRecord]:
        """
        :param path: A file of the dataset with one record per line.
        :return: Its records in file order.
        """
        with path.open() as file:
            return [cls.from_json(payload=json.loads(line)) for line in file]

    @property
    def training_text(self) -> str:
        """
        The whole chat as the language model is trained on it.
        """
        return "".join(message.to_chatml_text() for message in self.messages)

    @property
    def prompt_text(self) -> str:
        """
        The chat up to where the model writes the plan, as the plan model prompts it.
        """
        return (
            "".join(
                message.to_chatml_text()
                for message in self.messages
                if message.role is not ChatRole.ASSISTANT
            )
            + ChatRole.ASSISTANT.chatml_message_opening
        )

    @property
    def expected_plan_text(self) -> str:
        """
        The plan of the record's one assistant message.
        """
        [plan_text] = [
            message.content
            for message in self.messages
            if message.role is ChatRole.ASSISTANT
        ]
        return plan_text


# %% plan writing
@dataclass(kw_only=True)
class PlanWriter(ABC):
    """
    A language model that continues chats with the assistant's plan.
    """

    @abstractmethod
    def write_plan_texts(self, *, prompt_texts: list[str]) -> list[str]:
        """
        :param prompt_texts: Chats up to where the assistant's plan starts.
        :return: What the model writes after each prompt until it ends its message, in
            prompt order.
        """


# %% scores
class PlanOutcome(StrEnum):
    """
    How a written plan compares with the plan of its record.
    """

    EXACT_MATCH = "exact_match"
    """
    The written text reads as the expected plan.
    """

    WRONG_PLAN = "wrong_plan"
    """
    The written text is in the plan language but reads as another plan.
    """

    UNPARSEABLE = "unparseable"
    """
    The written text is not in the plan language.
    """


@dataclass(frozen=True, kw_only=True)
class WrittenPlan:
    """
    The plan a model wrote for a record, next to the plan the record holds.
    """

    expected_plan_text: str
    """
    The plan of the record.
    """

    written_plan_text: str
    """
    What the model wrote.
    """

    @property
    def outcome(self) -> PlanOutcome:
        """
        How the written plan compares with the expected one.
        """
        written_plan = InstructionPlan.read_python_text(text=self.written_plan_text)
        if isinstance(written_plan, PlanLanguageError):
            return PlanOutcome.UNPARSEABLE
        if written_plan == InstructionPlan.from_python_text(
            text=self.expected_plan_text
        ):
            return PlanOutcome.EXACT_MATCH
        return PlanOutcome.WRONG_PLAN


@dataclass(frozen=True, kw_only=True)
class PlanScore:
    """
    How well a model writes the plans of a set of records.
    """

    record_count: int
    """
    How many records were scored.
    """

    exact_match_share: float
    """
    The share of records whose written plan is the expected plan.
    """

    parseable_share: float
    """
    The share of records whose written text is in the plan language.
    """

    misses: tuple[WrittenPlan, ...]
    """
    The first few written plans that are not the expected plan, to read.
    """


@dataclass(kw_only=True)
class PlanScorer:
    """
    Lets a model write the plans of records and scores them.
    """

    plan_writer: PlanWriter
    """
    The model being scored.
    """

    miss_example_count: int = 3
    """
    How many wrong plans a score keeps to read.
    """

    def score_records(self, *, records: list[TrainingRecord]) -> PlanScore:
        """
        :param records: At least one record.
        :return: How well the model writes their plans.
        """
        written_texts = self.plan_writer.write_plan_texts(
            prompt_texts=[record.prompt_text for record in records]
        )
        written_plans = [
            WrittenPlan(
                expected_plan_text=record.expected_plan_text,
                written_plan_text=written_text,
            )
            for record, written_text in zip(records, written_texts, strict=True)
        ]
        outcomes = [written_plan.outcome for written_plan in written_plans]
        outcome_counts = Counter(outcomes)
        return PlanScore(
            record_count=len(records),
            exact_match_share=outcome_counts[PlanOutcome.EXACT_MATCH] / len(records),
            parseable_share=1 - outcome_counts[PlanOutcome.UNPARSEABLE] / len(records),
            misses=tuple(
                written_plan
                for written_plan, outcome in zip(written_plans, outcomes)
                if outcome is not PlanOutcome.EXACT_MATCH
            )[: self.miss_example_count],
        )


# %% trainer callback
class TrainerLogKey(StrEnum):
    """
    The keys of an entry of the trainer's log history that a training run reports.
    """

    STEP = "step"
    """
    The optimizer step the entry was logged at.
    """

    TRAINING_LOSS = "loss"
    """
    The mean training loss since the previous entry.
    """

    EVALUATION_LOSS = "eval_loss"
    """
    The loss on the validation records.
    """


class PlanMetricKey(StrEnum):
    """
    The evaluation metrics the plan score adds, as the trainer names metrics.
    """

    EXACT_MATCH = "eval_plan_exact_match"
    """
    :attr:`PlanScore.exact_match_share` of the scored validation records.
    """

    PARSEABLE = "eval_plan_parseable"
    """
    :attr:`PlanScore.parseable_share` of the scored validation records.
    """


@dataclass(kw_only=True, eq=False)
class PlanAccuracyCallback(TrainerCallback):
    """
    Scores the plans of fixed validation records at every evaluation, logs the score
    and adds it to the metrics by which the trainer keeps the best checkpoint and stops
    early.

    .. note:: Add it before :class:`transformers.EarlyStoppingCallback`, which reads
        the metrics after it.
    """

    scorer: PlanScorer
    """
    Scores the model being trained.
    """

    records: list[TrainingRecord]
    """
    The validation records scored at every evaluation.
    """

    trainer: Trainer
    """
    The trainer whose logs receive the score.
    """

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, float],
        **kwargs: Any,
    ) -> None:
        """
        Unlike :meth:`transformers.TrainerCallback.on_evaluate`, adds the
        :class:`PlanMetricKey` metrics of :attr:`records` to *metrics* and logs them.
        """
        score = self.scorer.score_records(records=self.records)
        plan_metrics = {
            PlanMetricKey.EXACT_MATCH.value: score.exact_match_share,
            PlanMetricKey.PARSEABLE.value: score.parseable_share,
        }
        metrics.update(plan_metrics)
        self.trainer.log(plan_metrics)
