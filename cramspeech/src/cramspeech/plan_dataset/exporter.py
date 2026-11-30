"""
Writes the dataset: training records from a file of ProcTHOR houses, records on other
maps to test with, and a manifest of what was written.

Run it as ``python -m cramspeech.plan_dataset.exporter``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from functools import cached_property
from enum import StrEnum
from pathlib import Path
from random import Random

from krrood.adapters.json_serializer import to_json
from llama_cpp import Llama
from semantic_digital_twin.predefined_maps.apartment_environment import (
    ApartmentEnvironment,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.world_source import WorldSource
from typing_extensions import Sequence

from cramspeech.plan_dataset.exceptions import TokenBudgetExceeded, UnverifiedOraclePlan
from cramspeech.plan_dataset.formatting import SingleTurnMapPromptFormatter
from cramspeech.plan_dataset.generator import EpisodeGenerator
from cramspeech.plan_dataset.manifest import DatasetManifest, SplitSummary
from cramspeech.plan_dataset.procthor_source import MeshlessProcthorWorldSource
from cramspeech.plan_dataset.scene import GeneralPurposeServiceRobotScene
from cramspeech.plan_dataset.state import SituationKind, SituationPerturber
from cramspeech.plan_dataset.verifier import PlanVerifier


# %% output
class OutputFileName(StrEnum):
    """
    The files the exporter writes into its output directory.
    """

    TRAIN = "train.jsonl"
    """
    The records of the houses to train on.
    """

    TEST_OUT_OF_DISTRIBUTION = "test_out_of_distribution.jsonl"
    """
    The records of maps that are no ProcTHOR houses.
    """

    MANIFEST = "manifest.json"
    """
    What was written.
    """


class ExporterFlag(StrEnum):
    """
    The command line flags of the exporter.
    """

    HOUSE_FILE = "--house-file"
    """
    The JSON Lines file of ProcTHOR houses to train on.
    """

    OUTPUT_DIRECTORY = "--output-directory"
    """
    Where the files are written.
    """

    TOKENIZER_MODEL_PATH = "--tokenizer-model-path"
    """
    The GGUF file of the model that is fine-tuned, whose vocabulary counts tokens.
    """

    RECORDS_PER_HOUSE = "--records-per-house"
    """
    How many records are written for each map.
    """

    SEED = "--seed"
    """
    Makes the choices of the generator repeatable.
    """


@dataclass(kw_only=True)
class DatasetExportConfiguration:
    """
    What to export and how.
    """

    house_file: Path
    """
    The JSON Lines file of ProcTHOR houses to train on, compressed with gzip if it ends in
    ``.gz``.
    """

    output_directory: Path
    """
    Where the files are written.
    """

    tokenizer_model_path: Path
    """
    The GGUF file of the model that is fine-tuned, whose vocabulary counts tokens.
    """

    records_per_house: int = 10
    """
    How many records are written for each map.
    """

    seed: int = 0
    """
    Makes the choices of the generator repeatable.
    """

    token_budget: int = 2048
    """
    The most tokens a record may have, which the context of the model holds.
    """


# %% exporter
@dataclass(frozen=True, kw_only=True)
class ExportedRecord:
    """
    One verified record of the dataset, ready to be written.
    """

    text: str
    """
    The record as one line of JSON.
    """

    token_count: int
    """
    How many tokens of the fine-tuned model's vocabulary the chat of the record takes.
    """


@dataclass(kw_only=True)
class DatasetExporter:
    """
    Generates, verifies and writes the records of a dataset.
    """

    configuration: DatasetExportConfiguration
    """
    What to export and how.
    """

    out_of_distribution_sources: tuple[WorldSource, ...] = field(
        default_factory=lambda: (KitchenEnvironment(), ApartmentEnvironment())
    )
    """
    The maps of the records to test with, which no training house resembles.
    """

    @cached_property
    def tokenizer(self) -> Llama:
        """
        The vocabulary of the fine-tuned model, which counts the tokens of a record.
        """
        return Llama(
            model_path=str(self.configuration.tokenizer_model_path),
            vocab_only=True,
            verbose=False,
        )

    def export_dataset(self) -> DatasetManifest:
        """
        Write the training and test records and the manifest into the output directory.

        :return: The manifest that was written.
        :raises UnverifiedOraclePlan: If a formatted record fails verification.
        :raises TokenBudgetExceeded: If a record has more tokens than the budget.
        """
        self.configuration.output_directory.mkdir(parents=True, exist_ok=True)
        manifest = DatasetManifest(
            train=self.export_split(
                file_name=OutputFileName.TRAIN,
                sources=MeshlessProcthorWorldSource.read_houses(
                    file_path=self.configuration.house_file
                ),
            ),
            test_out_of_distribution=self.export_split(
                file_name=OutputFileName.TEST_OUT_OF_DISTRIBUTION,
                sources=self.out_of_distribution_sources,
            ),
        )
        (self.configuration.output_directory / OutputFileName.MANIFEST).write_text(
            json.dumps(to_json(manifest), indent=2) + "\n"
        )
        return manifest

    def export_split(
        self,
        *,
        file_name: OutputFileName,
        sources: Sequence[WorldSource],
    ) -> SplitSummary:
        """
        Write the records of some maps to one file.

        :param file_name: The file to write in the output directory.
        :param sources: The maps. Each gets its own generator seed from the
            configuration's seed, the file and its position.
        :return: What was written.
        """
        records = []
        for index, source in enumerate(sources):
            scene = GeneralPurposeServiceRobotScene.from_world(
                world=source.create_world()
            )
            random_number_generator = Random(
                f"{self.configuration.seed}:{file_name}:{index}"
            )
            for _ in range(self.configuration.records_per_house):
                records.append(
                    self.write_record(
                        scene=scene, random_number_generator=random_number_generator
                    )
                )
        (self.configuration.output_directory / file_name).write_text(
            "".join(f"{record.text}\n" for record in records)
        )
        return SplitSummary(
            record_count=len(records),
            maximum_token_count=max(record.token_count for record in records),
        )

    def write_record(
        self, *, scene: GeneralPurposeServiceRobotScene, random_number_generator: Random
    ) -> ExportedRecord:
        """
        :param scene: The map of the record.
        :param random_number_generator: Chooses everything about the episode.
        :return: One training record as text and its token count.
        :raises UnverifiedOraclePlan: If the formatted record fails verification.
        :raises TokenBudgetExceeded: If the record has more tokens than the budget.
        """
        context = SituationPerturber().build_episode_context(
            scene=scene,
            situation=SituationKind.CLEAN_MAP,
            random_number_generator=random_number_generator,
        )
        episode = EpisodeGenerator().generate_episode(
            context=context, random_number_generator=random_number_generator
        )
        formatted_episode = SingleTurnMapPromptFormatter().format_episode(
            episode=episode
        )
        plan_text = formatted_episode.messages[-1].content
        result = PlanVerifier().verify_plan(
            plan_text=plan_text,
            scene=context.scene,
            truth_state=context.truth_state,
            goals=episode.goals,
            revealed_entity_identifiers=formatted_episode.revealed_entity_identifiers,
        )
        if not result.is_verified:
            raise UnverifiedOraclePlan(plan_text=plan_text, result=result)
        token_count = len(
            self.tokenizer.tokenize(
                formatted_episode.to_chatml_text().encode(), add_bos=False, special=True
            )
        )
        if token_count > self.configuration.token_budget:
            raise TokenBudgetExceeded(
                token_count=token_count, token_budget=self.configuration.token_budget
            )
        return ExportedRecord(
            text=formatted_episode.to_record_text(), token_count=token_count
        )

    @classmethod
    def run_from_command_line(cls) -> None:
        """
        Export the dataset the command line flags describe.
        """
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(ExporterFlag.HOUSE_FILE, type=Path, required=True)
        parser.add_argument(ExporterFlag.OUTPUT_DIRECTORY, type=Path, required=True)
        parser.add_argument(ExporterFlag.TOKENIZER_MODEL_PATH, type=Path, required=True)
        parser.add_argument(ExporterFlag.RECORDS_PER_HOUSE, type=int)
        parser.add_argument(ExporterFlag.SEED, type=int)
        given = {
            name: value
            for name, value in vars(parser.parse_args()).items()
            if value is not None
        }
        configuration = DatasetExportConfiguration(**given)
        manifest = cls(configuration=configuration).export_dataset()
        print(json.dumps(to_json(manifest), indent=2))


if __name__ == "__main__":
    DatasetExporter.run_from_command_line()
