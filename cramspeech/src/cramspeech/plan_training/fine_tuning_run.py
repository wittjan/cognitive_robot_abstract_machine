"""
The settings of a fine-tuning run and the summary it writes.

They live apart from the run so that their classes keep their module name when the run
is started as a script, which the serialized summary records.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import torch
from typing_extensions import TYPE_CHECKING

from cramspeech.plan_training.plan_scoring import PlanScore, TrainerLogKey

if TYPE_CHECKING:
    from trl import SFTTrainer


# %% settings
class LoraTargetModule(StrEnum):
    """
    The linear layers of a Qwen2.5 decoder layer that LoRA can adapt.
    """

    QUERY_PROJECTION = "q_proj"
    """
    The query projection of attention.
    """

    KEY_PROJECTION = "k_proj"
    """
    The key projection of attention.
    """

    VALUE_PROJECTION = "v_proj"
    """
    The value projection of attention.
    """

    OUTPUT_PROJECTION = "o_proj"
    """
    The output projection of attention.
    """

    GATE_PROJECTION = "gate_proj"
    """
    The gate projection of the feed-forward block.
    """

    UP_PROJECTION = "up_proj"
    """
    The up projection of the feed-forward block.
    """

    DOWN_PROJECTION = "down_proj"
    """
    The down projection of the feed-forward block.
    """


class GgufQuantization(StrEnum):
    """
    The number formats of the exported GGUF file, as Unsloth names them.
    """

    Q4_K_M = "q4_k_m"
    """
    Four bits for most weights, six bits for half of the most sensitive ones.
    """

    Q8_0 = "q8_0"
    """
    Eight bits for every weight.
    """

    F16 = "f16"
    """
    Unquantized 16-bit floats.
    """


class TrainingOptimizer(StrEnum):
    """
    The optimizers a run can update the LoRA matrices with, as Unsloth names them.
    """

    ADAMW_FLASH = "adamw_flash"
    """
    FlashAdamW of the flashoptim package, which keeps the optimizer state in fewer
    bytes per parameter.

    .. note:: It runs only on NVIDIA graphics cards and needs flashoptim installed.
    """

    ADAMW_TORCH = "adamw_torch"
    """
    The AdamW of PyTorch.
    """


@dataclass(frozen=True, kw_only=True)
class FineTuningConfiguration:
    """
    Every setting of a fine-tuning run.
    """

    dataset_directory: Path
    """
    The directory the plan dataset was exported to.
    """

    run_directory: Path
    """
    The directory the run writes to, which must not exist yet.
    """

    base_model_name: str = "unsloth/Qwen2.5-3B-Instruct"
    """
    The Hugging Face name of the model to fine-tune.
    """

    maximum_sequence_length: int = 2048
    """
    The most tokens of one record, as long as the plan model's context.
    """

    lora_rank: int = 32
    """
    The rank of the LoRA matrices.
    """

    lora_alpha: int = 64
    """
    Scales what LoRA adds to a layer by this value over :attr:`lora_rank`.
    """

    lora_dropout: float = 0.05
    """
    The share of LoRA inputs dropped during training.
    """

    lora_target_modules: tuple[LoraTargetModule, ...] = tuple(LoraTargetModule)
    """
    The layers LoRA adapts.
    """

    optimizer: TrainingOptimizer = TrainingOptimizer.ADAMW_TORCH
    """
    The optimizer that updates the LoRA matrices.
    """

    learning_rate: float = 2e-4
    """
    The learning rate after warmup, decayed along a cosine to zero.
    """

    warmup_share: float = 0.03
    """
    The share of all training steps over which the learning rate rises from zero.
    """

    weight_decay: float = 0.01
    """
    The decoupled weight decay of the optimizer.
    """

    neftune_noise_alpha: float = 5.0
    """
    The scale of the NEFTune noise added to the token embeddings during training.
    """

    training_batch_size: int = 8
    """
    The records of one forward pass.
    """

    gradient_accumulation_steps: int = 2
    """
    The forward passes whose gradients make one optimizer step.
    """

    maximum_step_count: int = 200
    """
    The optimizer steps after which training stops at the latest, about two passes over
    1,500 records at the default batch.
    """

    evaluation_interval_steps: int = 25
    """
    The optimizer steps between two evaluations and checkpoints.
    """

    logging_interval_steps: int = 10
    """
    The optimizer steps between two logged training losses.
    """

    validation_loss_record_count: int = 512
    """
    How many validation records, drawn once, the validation loss is computed on.
    """

    plan_accuracy_record_count: int = 96
    """
    How many validation records, drawn once, the model writes plans for at every
    evaluation.
    """

    early_stopping_patience: int = 3
    """
    How many evaluations in a row may fail to improve the plan exact match before
    training stops.
    """

    early_stopping_threshold: float = 0.0
    """
    How much the plan exact match must rise over its best value to count as improved.
    """

    test_record_count: int = 500
    """
    How many records of each test file, drawn once, the best model is scored on.
    """

    generation_batch_size: int = 4
    """
    How many plans the model writes at once.
    """

    maximum_plan_token_count: int = 256
    """
    The most tokens the model writes for one plan.
    """

    record_limit: int | None = 1500
    """
    The most records read from the training and the validation file.
    """

    seed: int = 0
    """
    Seeds the drawn records, the LoRA initialization and the order of training.
    """

    export_gguf: bool = True
    """
    Whether the best model is exported as a GGUF file.
    """

    gguf_quantization: GgufQuantization = GgufQuantization.Q4_K_M
    """
    The number format of the exported GGUF file.
    """


# %% summary
class StopReason(StrEnum):
    """
    Why training ended.
    """

    EARLY_STOPPING = "early_stopping"
    """
    The plan exact match stopped improving for the patience.
    """

    STEP_LIMIT = "step_limit"
    """
    Training ran for the most steps.
    """


@dataclass(frozen=True, kw_only=True)
class FineTuningSummary:
    """
    What a fine-tuning run did and how well its best model writes plans.
    """

    configuration: FineTuningConfiguration
    """
    The settings of the run.
    """

    stop_reason: StopReason
    """
    Why training ended.
    """

    step_count: int
    """
    The optimizer steps taken.
    """

    seconds_per_step: float
    """
    The training time per optimizer step, evaluations included.
    """

    peak_gpu_memory_gigabytes: float
    """
    The most graphics card memory PyTorch held at once.
    """

    best_step: int | None
    """
    The step of the checkpoint with the best plan exact match, which the run kept, or
    none if training ended before its first evaluation.
    """

    best_plan_exact_match: float | None
    """
    The plan exact match of the validation records at :attr:`best_step`.
    """

    final_training_loss: float | None
    """
    The training loss logged last, or none if training ended before the first log.
    """

    best_evaluation_loss: float | None
    """
    The lowest validation loss of any evaluation.
    """

    evaluation_minus_training_loss: float | None
    """
    :attr:`best_evaluation_loss` minus :attr:`final_training_loss`, which grows as the
    model overfits.
    """

    test_score: PlanScore
    """
    The best model on records of the test houses.
    """

    out_of_distribution_test_score: PlanScore
    """
    The best model on records of maps that are no ProcTHOR houses.
    """

    @classmethod
    def from_trainer(
        cls,
        *,
        configuration: FineTuningConfiguration,
        trainer: SFTTrainer,
        training_seconds: float,
        test_score: PlanScore,
        out_of_distribution_test_score: PlanScore,
    ) -> FineTuningSummary:
        """
        :param configuration: The settings of the run.
        :param trainer: The trainer after training.
        :param training_seconds: How long training took.
        :param test_score: The best model on the test records.
        :param out_of_distribution_test_score: The best model on the out of
            distribution test records.
        :return: The summary of the run.
        """
        state = trainer.state
        training_losses = [
            entry[TrainerLogKey.TRAINING_LOSS]
            for entry in state.log_history
            if TrainerLogKey.TRAINING_LOSS in entry
        ]
        best_evaluation_loss = min(
            (
                entry[TrainerLogKey.EVALUATION_LOSS]
                for entry in state.log_history
                if TrainerLogKey.EVALUATION_LOSS in entry
            ),
            default=None,
        )
        final_training_loss = training_losses[-1] if training_losses else None
        return cls(
            configuration=configuration,
            stop_reason=StopReason.EARLY_STOPPING
            if state.global_step < state.max_steps
            else StopReason.STEP_LIMIT,
            step_count=state.global_step,
            seconds_per_step=training_seconds / state.global_step,
            peak_gpu_memory_gigabytes=torch.cuda.max_memory_allocated() / 2**30,
            best_step=state.best_global_step,
            best_plan_exact_match=state.best_metric,
            final_training_loss=final_training_loss,
            best_evaluation_loss=best_evaluation_loss,
            evaluation_minus_training_loss=None
            if best_evaluation_loss is None or final_training_loss is None
            else best_evaluation_loss - final_training_loss,
            test_score=test_score,
            out_of_distribution_test_score=out_of_distribution_test_score,
        )
