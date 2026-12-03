"""
Fine-tunes a language model with LoRA on the plan dataset, keeps the checkpoint that
writes the most validation plans right, and exports it as the GGUF file
:class:`cramspeech.inference.plan_model.PlanModel` loads.

It needs Unsloth, which the workspace environment does not install, so it runs in an
environment of its own, as ``cramspeech/README.md`` describes::

    python -m cramspeech.plan_training.supervised_fine_tuning --help
"""

from __future__ import annotations

from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

import argparse
import json
import os
import time
from dataclasses import MISSING, dataclass, fields
from enum import Enum, StrEnum
from functools import cached_property
from pathlib import Path
from random import Random

import torch
from datasets import Dataset
from krrood.adapters.json_serializer import to_json
from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from peft import PeftModel
from transformers import EarlyStoppingCallback, PreTrainedTokenizerBase, TensorType
from transformers.trainer_utils import IntervalStrategy, SaveStrategy, SchedulerType
from trl import SFTConfig, SFTTrainer
from typing_extensions import Any, get_args, get_origin, get_type_hints

from cramspeech.plan_dataset.formatting import ChatMarkerToken, ChatRole
from cramspeech.plan_dataset.manifest import OutputFileName
from cramspeech.plan_training.exceptions import RunDirectoryExists
from cramspeech.plan_training.fine_tuning_run import (
    FineTuningConfiguration,
    FineTuningSummary,
)
from cramspeech.plan_training.plan_scoring import (
    PlanAccuracyCallback,
    PlanMetricKey,
    PlanScorer,
    PlanWriter,
    TrainingRecord,
)


# %% run directory
class RunDirectoryEntry(PathEnumeration):
    """
    What a run writes into its run directory.
    """

    CHECKPOINTS = Path("checkpoints")
    """
    The checkpoints of the evaluation steps, of which the best and the latest are kept.
    """

    TENSORBOARD = Path("tensorboard")
    """
    The TensorBoard logs of losses, learning rate and plan scores.
    """

    LORA_ADAPTER = Path("lora_adapter")
    """
    The LoRA adapter of the best checkpoint with its tokenizer.
    """

    MERGED_MODEL = Path("merged_model")
    """
    The best model merged into the base model at 16 bits, from which Unsloth converts
    the GGUF file into the sibling directory ``merged_model_gguf``.
    """

    SUMMARY = Path("summary.json")
    """
    The :class:`FineTuningSummary` of the run.
    """


class EnvironmentVariable(StrEnum):
    """
    The environment variables a run sets for the libraries it uses.
    """

    TENSORBOARD_LOGGING_DIR = "TENSORBOARD_LOGGING_DIR"
    """
    Where the trainer writes its TensorBoard logs.
    """


class ExperimentTracker(StrEnum):
    """
    The integrations the trainer reports its logs to.
    """

    TENSORBOARD = "tensorboard"
    """
    TensorBoard event files.
    """


class DatasetColumn(StrEnum):
    """
    The columns of the datasets the trainer reads.
    """

    INPUT_IDS = "input_ids"
    """
    The tokens of the whole chat of a record.
    """


# %% plan writing
@dataclass(kw_only=True)
class LanguageModelPlanWriter(PlanWriter):
    """
    Writes plans with the model being fine-tuned, greedily and in batches.
    """

    model: PeftModel
    """
    The model with its LoRA adapter.
    """

    tokenizer: PreTrainedTokenizerBase
    """
    The tokenizer of the model.
    """

    batch_size: int
    """
    How many plans the model writes at once.
    """

    maximum_plan_token_count: int
    """
    The most tokens the model writes for one plan.
    """

    @cached_property
    def end_of_message_token_identifier(self) -> int:
        """
        The token with which the model ends its message.
        """
        return self.tokenizer.convert_tokens_to_ids(ChatMarkerToken.END.value)

    def write_plan_texts(self, *, prompt_texts: list[str]) -> list[str]:
        FastLanguageModel.for_inference(self.model)
        plan_texts = [
            plan_text
            for start in range(0, len(prompt_texts), self.batch_size)
            for plan_text in self.write_batch(
                prompt_texts=prompt_texts[start : start + self.batch_size]
            )
        ]
        FastLanguageModel.for_training(self.model)
        return plan_texts

    @torch.inference_mode()
    def write_batch(self, *, prompt_texts: list[str]) -> list[str]:
        """
        :param prompt_texts: At most :attr:`batch_size` prompts.
        :return: What the model writes after each prompt, without the end of its
            message.
        """
        inputs = self.tokenizer(
            prompt_texts,
            return_tensors=TensorType.PYTORCH,
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        ).to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.maximum_plan_token_count,
            do_sample=False,
            eos_token_id=self.end_of_message_token_identifier,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        return self.tokenizer.batch_decode(
            outputs[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )


# %% fine-tuning
@dataclass(kw_only=True)
class PlanModelFineTuning:
    """
    One fine-tuning run from the dataset to the LoRA adapter, the summary and the GGUF
    file in the run directory.
    """

    configuration: FineTuningConfiguration
    """
    The settings of the run.
    """

    @classproperty
    def kept_checkpoint_count(cls) -> int:
        """
        How many checkpoints the trainer keeps besides the best one: the latest.
        """
        return 1

    @cached_property
    def random_number_generator(self) -> Random:
        """
        Draws the validation and test records the run scores.
        """
        return Random(self.configuration.seed)

    def run(self) -> FineTuningSummary:
        """
        Trains, scores the best model on the test files, saves its adapter and summary,
        and exports it as GGUF if the configuration asks for it.

        :return: The summary the run wrote.
        :raises RunDirectoryExists: If the run directory exists already.
        """
        run_directory = self.configuration.run_directory
        if run_directory.exists():
            raise RunDirectoryExists(run_directory=run_directory)
        run_directory.mkdir(parents=True)
        os.environ[EnvironmentVariable.TENSORBOARD_LOGGING_DIR] = str(
            run_directory / RunDirectoryEntry.TENSORBOARD
        )
        model, tokenizer = self.load_model()
        plan_scorer = PlanScorer(
            plan_writer=LanguageModelPlanWriter(
                model=model,
                tokenizer=tokenizer,
                batch_size=self.configuration.generation_batch_size,
                maximum_plan_token_count=self.configuration.maximum_plan_token_count,
            )
        )
        trainer = self.build_trainer(
            model=model, tokenizer=tokenizer, plan_scorer=plan_scorer
        )
        started_at = time.monotonic()
        trainer.train()
        training_seconds = time.monotonic() - started_at
        model.save_pretrained(run_directory / RunDirectoryEntry.LORA_ADAPTER)
        tokenizer.save_pretrained(run_directory / RunDirectoryEntry.LORA_ADAPTER)
        summary = FineTuningSummary.from_trainer(
            configuration=self.configuration,
            trainer=trainer,
            training_seconds=training_seconds,
            test_score=plan_scorer.score_records(
                records=self.draw_test_records(file_name=OutputFileName.TEST)
            ),
            out_of_distribution_test_score=plan_scorer.score_records(
                records=self.draw_test_records(
                    file_name=OutputFileName.TEST_OUT_OF_DISTRIBUTION
                )
            ),
        )
        (run_directory / RunDirectoryEntry.SUMMARY).write_text(
            json.dumps(to_json(summary), indent=2) + "\n"
        )
        if self.configuration.export_gguf:
            model.save_pretrained_gguf(
                str(run_directory / RunDirectoryEntry.MERGED_MODEL),
                tokenizer,
                quantization_method=self.configuration.gguf_quantization.value,
            )
        return summary

    def load_model(self) -> tuple[PeftModel, PreTrainedTokenizerBase]:
        """
        :return: The base model with fresh LoRA matrices, and its tokenizer.
        """
        configuration = self.configuration
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=configuration.base_model_name,
            max_seq_length=configuration.maximum_sequence_length,
            load_in_4bit=False,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=configuration.lora_rank,
            lora_alpha=configuration.lora_alpha,
            lora_dropout=configuration.lora_dropout,
            target_modules=[
                module.value for module in configuration.lora_target_modules
            ],
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=configuration.seed,
        )
        return model, tokenizer

    def build_trainer(
        self,
        *,
        model: PeftModel,
        tokenizer: PreTrainedTokenizerBase,
        plan_scorer: PlanScorer,
    ) -> SFTTrainer:
        """
        :param model: The model to train.
        :param tokenizer: Its tokenizer.
        :param plan_scorer: Scores the plans the model writes.
        :return: A trainer that learns only the plans, evaluates loss and plan accuracy
            on drawn validation records, keeps the best checkpoint and stops early.
        """
        configuration = self.configuration
        training_records = self.read_records(file_name=OutputFileName.TRAIN)
        validation_records = self.read_records(file_name=OutputFileName.VALIDATION)
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=self.tokenize_records(
                records=training_records, tokenizer=tokenizer
            ),
            eval_dataset=self.tokenize_records(
                records=self.draw_records(
                    records=validation_records,
                    count=configuration.validation_loss_record_count,
                ),
                tokenizer=tokenizer,
            ),
            args=SFTConfig(
                output_dir=str(
                    configuration.run_directory / RunDirectoryEntry.CHECKPOINTS
                ),
                max_length=configuration.maximum_sequence_length,
                per_device_train_batch_size=configuration.training_batch_size,
                per_device_eval_batch_size=configuration.training_batch_size,
                gradient_accumulation_steps=configuration.gradient_accumulation_steps,
                max_steps=configuration.maximum_step_count,
                learning_rate=configuration.learning_rate,
                lr_scheduler_type=SchedulerType.COSINE,
                warmup_steps=configuration.warmup_share,
                weight_decay=configuration.weight_decay,
                neftune_noise_alpha=configuration.neftune_noise_alpha,
                optim=configuration.optimizer.value,
                # Padding-free batches crash the backward pass of Qwen2.5 on ROCm.
                padding_free=False,
                eval_strategy=IntervalStrategy.STEPS,
                eval_steps=configuration.evaluation_interval_steps,
                save_strategy=SaveStrategy.STEPS,
                save_steps=configuration.evaluation_interval_steps,
                save_total_limit=self.kept_checkpoint_count,
                load_best_model_at_end=True,
                metric_for_best_model=PlanMetricKey.EXACT_MATCH.value,
                greater_is_better=True,
                logging_steps=configuration.logging_interval_steps,
                report_to=[ExperimentTracker.TENSORBOARD.value],
                seed=configuration.seed,
                data_seed=configuration.seed,
            ),
        )
        trainer = train_on_responses_only(
            trainer,
            instruction_part=ChatRole.USER.chatml_message_opening,
            response_part=ChatRole.ASSISTANT.chatml_message_opening,
        )
        trainer.add_callback(
            PlanAccuracyCallback(
                scorer=plan_scorer,
                records=self.draw_records(
                    records=validation_records,
                    count=configuration.plan_accuracy_record_count,
                ),
                trainer=trainer,
            )
        )
        trainer.add_callback(
            EarlyStoppingCallback(
                early_stopping_patience=configuration.early_stopping_patience,
                early_stopping_threshold=configuration.early_stopping_threshold,
            )
        )
        return trainer

    def read_records(self, *, file_name: OutputFileName) -> list[TrainingRecord]:
        """
        :param file_name: A file of the dataset.
        :return: Its records, at most :attr:`FineTuningConfiguration.record_limit`.
        """
        records = TrainingRecord.read_json_lines(
            path=self.configuration.dataset_directory / file_name
        )
        return records[: self.configuration.record_limit]

    def draw_records(
        self, *, records: list[TrainingRecord], count: int
    ) -> list[TrainingRecord]:
        """
        :param records: The records to draw from.
        :param count: How many to draw.
        :return: That many records, or all of them if there are fewer.
        """
        return self.random_number_generator.sample(records, min(count, len(records)))

    def draw_test_records(self, *, file_name: OutputFileName) -> list[TrainingRecord]:
        """
        :param file_name: A test file of the dataset.
        :return: :attr:`FineTuningConfiguration.test_record_count` of its records.
        """
        return self.draw_records(
            records=TrainingRecord.read_json_lines(
                path=self.configuration.dataset_directory / file_name
            ),
            count=self.configuration.test_record_count,
        )

    @staticmethod
    def tokenize_records(
        *, records: list[TrainingRecord], tokenizer: PreTrainedTokenizerBase
    ) -> Dataset:
        """
        :param records: The records to train or evaluate on.
        :param tokenizer: The tokenizer of the model.
        :return: The tokens of each record's training text, with no token added.
        """
        return Dataset.from_dict(
            {
                DatasetColumn.INPUT_IDS.value: tokenizer(
                    [record.training_text for record in records],
                    add_special_tokens=False,
                ).input_ids
            }
        )


# %% command line
@dataclass(kw_only=True)
class FineTuningCommandLine:
    """
    Reads a :class:`FineTuningConfiguration` from the command line, with one flag per
    field and the field's default for every flag not given.
    """

    @staticmethod
    def flag_settings(*, field_type: Any) -> dict[str, Any]:
        """
        :param field_type: The type of a configuration field.
        :return: The :meth:`argparse.ArgumentParser.add_argument` settings that read it.
        """
        if field_type is bool:
            return {"action": argparse.BooleanOptionalAction}
        if get_origin(field_type) is tuple:
            element_type = get_args(field_type)[0]
            return {"type": element_type, "nargs": "+", "choices": list(element_type)}
        if get_args(field_type):
            [value_type] = [
                argument
                for argument in get_args(field_type)
                if argument is not type(None)
            ]
            return {"type": value_type}
        if isinstance(field_type, type) and issubclass(field_type, Enum):
            return {"type": field_type, "choices": list(field_type)}
        return {"type": field_type}

    @staticmethod
    def describe_default(*, default: Any) -> str:
        """
        :param default: The default of a configuration field.
        :return: The default as the command line would give it.
        """
        if isinstance(default, tuple):
            return f"default: {' '.join(map(str, default))}"
        return f"default: {default}"

    def read_configuration(self) -> FineTuningConfiguration:
        """
        :return: The configuration the command line describes.
        """
        parser = argparse.ArgumentParser(description=__doc__)
        field_types = get_type_hints(FineTuningConfiguration)
        for configuration_field in fields(FineTuningConfiguration):
            is_required = configuration_field.default is MISSING
            parser.add_argument(
                f"--{configuration_field.name.replace('_', '-')}",
                dest=configuration_field.name,
                required=is_required,
                default=argparse.SUPPRESS,
                help=None
                if is_required
                else self.describe_default(default=configuration_field.default),
                **self.flag_settings(field_type=field_types[configuration_field.name]),
            )
        given = vars(parser.parse_args())
        return FineTuningConfiguration(
            **{
                name: tuple(value) if isinstance(value, list) else value
                for name, value in given.items()
            }
        )


if __name__ == "__main__":
    summary = PlanModelFineTuning(
        configuration=FineTuningCommandLine().read_configuration()
    ).run()
    print(json.dumps(to_json(summary), indent=2))
