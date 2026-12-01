"""
What the fine-tuning trains on and how it scores the plans the model writes: the text of
a record, the plan score, and early stopping and checkpoint choice by that score.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from random import Random

import pytest
import torch
from cramspeech.inference.plan_model import PlanModel
from cramspeech.plan_dataset.formatting import (
    FormattedEpisode,
    SingleTurnMapPromptFormatter,
)
from cramspeech.plan_dataset.generator import EpisodeGenerator, GeneratedEpisode
from cramspeech.plan_dataset.state import EpisodeContext
from cramspeech.plan_dataset.templates import ChoiceBalance
from cramspeech.plan_training.fine_tuning_run import (
    FineTuningConfiguration,
    FineTuningSummary,
)
from cramspeech.plan_training.plan_scoring import (
    PlanAccuracyCallback,
    PlanMetricKey,
    PlanScore,
    PlanScorer,
    TrainerLogKey,
    TrainingRecord,
    WrittenPlan,
)
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

from ..dataset.language_model_stand_ins import LanguageModelWritingText
from ..dataset.plan_training_stand_ins import (
    ModelApproachingItsTarget,
    PlanWriterAnsweringFromScript,
)


# %% records
@dataclass(frozen=True, kw_only=True)
class ExportedEpisode:
    """
    A generated episode with the chat the exporter writes for it and the record read
    back from that chat.
    """

    episode: GeneratedEpisode
    """
    The generated episode.
    """

    chat: FormattedEpisode
    """
    The chat the exporter writes.
    """

    record: TrainingRecord
    """
    The record read back from the written chat.
    """


@pytest.fixture
def exported_episode(house_context: EpisodeContext) -> ExportedEpisode:
    """
    An episode on the first fixture house, written as a record and read back.
    """
    episode = EpisodeGenerator().generate_episode(
        context=house_context,
        random_number_generator=Random(0),
        kind_balance=ChoiceBalance(),
    )
    chat = SingleTurnMapPromptFormatter().format_episode(episode=episode)
    return ExportedEpisode(
        episode=episode,
        chat=chat,
        record=TrainingRecord.from_json(payload=json.loads(chat.to_record_text())),
    )


def test_a_record_trains_on_the_chat_the_exporter_formatted(
    exported_episode: ExportedEpisode,
) -> None:
    """
    The training text of a record read from the dataset is the chat the formatter wrote
    for its episode.
    """
    assert (
        exported_episode.record.training_text == exported_episode.chat.to_chatml_text()
    )


def test_a_record_prompts_as_the_plan_model_does(
    exported_episode: ExportedEpisode,
) -> None:
    """
    The prompt of a record is the prompt the plan model gives its language model for the
    same map and instruction, so scoring during training scores what inference sees.
    """
    episode = exported_episode.episode
    language_model = LanguageModelWritingText(text=episode.plan.to_python_text())
    plan_model = PlanModel(model_path=Path("trained_plan_model.gguf"))
    plan_model.language_model = language_model

    plan_model.write_plan(instruction=episode.instruction, context=episode.context)

    assert language_model.prompts == [exported_episode.record.prompt_text]


# %% score
def test_the_score_counts_right_wrong_and_unparseable_plans(
    four_records: list[TrainingRecord],
) -> None:
    """
    Two right plans, another record's plan and text outside the plan language score half
    the plans right and three quarters parseable, and keep the misses to read.
    """
    other_records_plan = WrittenPlan(
        expected_plan_text=four_records[1].expected_plan_text,
        written_plan_text=four_records[0].expected_plan_text,
    )
    cut_off_plan = WrittenPlan(
        expected_plan_text=four_records[2].expected_plan_text,
        written_plan_text=four_records[2].expected_plan_text[:-1],
    )
    plan_writer = PlanWriterAnsweringFromScript(
        answers_per_call=[
            [
                four_records[0].expected_plan_text,
                other_records_plan.written_plan_text,
                cut_off_plan.written_plan_text,
                four_records[3].expected_plan_text,
            ]
        ]
    )

    score = PlanScorer(plan_writer=plan_writer).score_records(records=four_records)

    assert score == PlanScore(
        record_count=4,
        exact_match_share=0.5,
        parseable_share=0.75,
        misses=(other_records_plan, cut_off_plan),
    )


# %% early stopping
def answers_with_right_count(
    *, records: list[TrainingRecord], right_count: int
) -> list[str]:
    """
    :param records: The records the answers are for.
    :param right_count: How many records, from the first, get their own plan.
    :return: Their plan for the first records and text outside the plan language for
        the rest.
    """
    return [
        record.expected_plan_text if index < right_count else "no plan"
        for index, record in enumerate(records)
    ]


@pytest.fixture
def trainer_stopped_by_plan_accuracy(
    tmp_path: Path, four_records: list[TrainingRecord]
) -> Trainer:
    """
    A trainer whose loss falls at every step while the plans of the four records are
    scored half, three quarters, three quarters and then half right at the evaluations
    after each step, with a patience of two evaluations.
    """
    plan_writer = PlanWriterAnsweringFromScript(
        answers_per_call=[
            answers_with_right_count(records=four_records, right_count=right_count)
            for right_count in (2, 3, 3, 2, 2, 2, 2, 2, 2, 2)
        ]
    )
    samples = [{"target": torch.tensor(1.0)}] * 4
    trainer = Trainer(
        model=ModelApproachingItsTarget(),
        args=TrainingArguments(
            output_dir=tmp_path,
            max_steps=10,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=4,
            optim="sgd",
            learning_rate=0.1,
            lr_scheduler_type="constant",
            eval_strategy="steps",
            eval_steps=1,
            save_steps=1,
            save_total_limit=2,
            logging_steps=1,
            load_best_model_at_end=True,
            metric_for_best_model=PlanMetricKey.EXACT_MATCH,
            greater_is_better=True,
            label_names=["target"],
            report_to="none",
            use_cpu=True,
        ),
        train_dataset=samples,
        eval_dataset=samples,
    )
    trainer.add_callback(
        PlanAccuracyCallback(
            scorer=PlanScorer(plan_writer=plan_writer),
            records=four_records,
            trainer=trainer,
        )
    )
    trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=2))
    trainer.train()
    return trainer


def test_training_stops_when_plan_accuracy_stops_improving_while_loss_falls(
    trainer_stopped_by_plan_accuracy: Trainer,
) -> None:
    """
    The plan score reaches the trainer's metrics, and training stops two evaluations
    after its best, although the validation loss still falls.
    """
    log_history = trainer_stopped_by_plan_accuracy.state.log_history
    evaluation_losses = [
        entry[TrainerLogKey.EVALUATION_LOSS]
        for entry in log_history
        if TrainerLogKey.EVALUATION_LOSS in entry
    ]

    assert [
        entry[PlanMetricKey.EXACT_MATCH]
        for entry in log_history
        if PlanMetricKey.EXACT_MATCH in entry
    ] == [0.5, 0.75, 0.75, 0.5]
    assert trainer_stopped_by_plan_accuracy.state.global_step == 4
    assert evaluation_losses == sorted(set(evaluation_losses), reverse=True)
    assert len(evaluation_losses) == 4


def test_the_checkpoint_with_the_best_plan_accuracy_is_loaded_at_the_end(
    trainer_stopped_by_plan_accuracy: Trainer,
) -> None:
    """
    After training stopped, the model is the one of the second step, which wrote the
    most plans right, not the one with the lowest loss.
    """
    [loss_at_best_step] = [
        entry[TrainerLogKey.EVALUATION_LOSS]
        for entry in trainer_stopped_by_plan_accuracy.state.log_history
        if TrainerLogKey.EVALUATION_LOSS in entry and entry[TrainerLogKey.STEP] == 2
    ]
    model = trainer_stopped_by_plan_accuracy.model

    assert model(target=torch.tensor([1.0]))["loss"].item() == pytest.approx(
        loss_at_best_step
    )


# %% run summary
def test_summary_of_a_run_that_ended_before_its_first_evaluation(
    tmp_path: Path,
) -> None:
    """
    A run that ends before it logs a training loss or scores a plan still gets its
    summary, without a best step, a training loss or a loss gap.
    """
    samples = [{"target": torch.tensor(1.0)}] * 2
    trainer = Trainer(
        model=ModelApproachingItsTarget(),
        args=TrainingArguments(
            output_dir=tmp_path / "checkpoints",
            max_steps=2,
            per_device_train_batch_size=1,
            optim="sgd",
            eval_strategy="steps",
            eval_steps=10,
            save_strategy="no",
            logging_steps=10,
            label_names=["target"],
            report_to="none",
            use_cpu=True,
        ),
        train_dataset=samples,
        eval_dataset=samples,
    )
    trainer.train()
    test_score = PlanScore(
        record_count=0, exact_match_share=0.0, parseable_share=0.0, misses=()
    )

    summary = FineTuningSummary.from_trainer(
        configuration=FineTuningConfiguration(
            dataset_directory=tmp_path, run_directory=tmp_path / "run"
        ),
        trainer=trainer,
        training_seconds=1.0,
        test_score=test_score,
        out_of_distribution_test_score=test_score,
    )

    assert summary.step_count == 2
    assert summary.best_step is None
    assert summary.best_plan_exact_match is None
    assert summary.final_training_loss is None
    assert summary.evaluation_minus_training_loss is None
