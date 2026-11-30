"""
Writes the dataset: training, validation and test records from the splits of the
ProcTHOR-10k houses, records on other maps to test with, and a manifest of what was
written.

Run it as ``python -m cramspeech.plan_dataset.exporter``.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from random import Random

from krrood.adapters.json_serializer import to_json
from llama_cpp import Llama
from semantic_digital_twin.predefined_maps.apartment_environment import (
    ApartmentEnvironment,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.world_source import WorldSource
from typing_extensions import Iterable, TextIO

from cramspeech.plan_dataset.exceptions import UnverifiedOraclePlan
from cramspeech.plan_dataset.formatting import ChatRole, SingleTurnMapPromptFormatter
from cramspeech.plan_dataset.generator import EpisodeGenerator, GeneratedEpisode
from cramspeech.plan_dataset.manifest import DatasetManifest, SplitSummary
from cramspeech.plan_dataset.plan_language import InstructionPlan, PlanAction
from cramspeech.plan_dataset.procthor_source import MeshlessProcthorWorldSource
from cramspeech.plan_dataset.scene import GeneralPurposeServiceRobotScene
from cramspeech.plan_dataset.state import SituationKind, SituationPerturber
from cramspeech.plan_dataset.templates import ChoiceBalance, CommandKind
from cramspeech.plan_dataset.verifier import PlanVerifier


# %% files
class OutputFileName(StrEnum):
    """
    The files the exporter writes into its output directory.
    """

    TRAIN = "train.jsonl"
    """
    The records of the houses to train on.
    """

    VALIDATION = "validation.jsonl"
    """
    The records of the houses to choose checkpoints and settings with.
    """

    TEST = "test.jsonl"
    """
    The records of the houses to report results on.
    """

    TEST_OUT_OF_DISTRIBUTION = "test_out_of_distribution.jsonl"
    """
    The records of maps that are no ProcTHOR houses.
    """

    MANIFEST = "manifest.json"
    """
    What was written.
    """


class ProcthorHouseFile(StrEnum):
    """
    The files of the ProcTHOR-10k archive, one per split, each holding one house per
    line.
    """

    TRAIN = "train.jsonl.gz"
    """
    The houses to train on.
    """

    VALIDATION = "val.jsonl.gz"
    """
    The houses to validate on.
    """

    TEST = "test.jsonl.gz"
    """
    The houses to test on.
    """


class ExporterFlag(StrEnum):
    """
    The command line flags of the exporter.
    """

    HOUSE_DIRECTORY = "--house-directory"
    """
    The directory of the ProcTHOR-10k archive files.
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
    How many records are written for each ProcTHOR house.
    """

    RECORDS_PER_OUT_OF_DISTRIBUTION_MAP = "--records-per-out-of-distribution-map"
    """
    How many records are written for each map that is no ProcTHOR house.
    """

    HOUSE_LIMIT = "--house-limit"
    """
    The most houses read from each archive file.
    """

    SEED = "--seed"
    """
    Makes the choices of the generator repeatable.
    """


# %% configuration
@dataclass(kw_only=True)
class DatasetExportConfiguration:
    """
    What to export and how.
    """

    house_directory: Path
    """
    The directory of the ProcTHOR-10k archive files, named as
    :class:`ProcthorHouseFile` names them.
    """

    output_directory: Path
    """
    Where the files are written.
    """

    tokenizer_model_path: Path
    """
    The GGUF file of the model that is fine-tuned, whose vocabulary counts tokens.
    """

    records_per_house: int = 3
    """
    How many records are written for each ProcTHOR house.
    """

    records_per_out_of_distribution_map: int = 50
    """
    How many records are written for each map that is no ProcTHOR house.
    """

    house_limit: int | None = None
    """
    The most houses read from each archive file, or none to read all of them.
    """

    attempts_per_record: int = 8
    """
    How many episodes are tried per record a map should get, since some maps allow
    few distinct instructions.
    """

    situation_weights: dict[SituationKind, int] = field(
        default_factory=lambda: {SituationKind.CLEAN_MAP: 3}
    )
    """
    How many times as often as each other situation a situation is wanted.
    """

    command_kind_weights: dict[CommandKind, int] = field(
        default_factory=lambda: {CommandKind.GO_TO_LOCATION: 3}
    )
    """
    How many times as often as each other command kind a kind is wanted. Going to a
    location is followed by finding an object, a described person or a named person,
    each wanted as often as any other kind.
    """

    seed: int = 0
    """
    Makes the choices of the generator repeatable.
    """

    token_budget: int = 2048
    """
    The most tokens a record may have, which the context of the model holds.
    """


# %% records
@dataclass(frozen=True, kw_only=True)
class ExportedRecord:
    """
    One verified record of the dataset, ready to be written.
    """

    user_turn: str
    """
    The user's turn of the record, used to drop exact duplicates.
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
class SplitRecords:
    """
    What was written to one file of records so far.
    """

    output: TextIO
    """
    The file the records are written to.
    """

    kind_balance: ChoiceBalance[CommandKind]
    """
    The command kinds of the records, of which the rarest are written next.
    """

    situation_balance: ChoiceBalance[SituationKind]
    """
    The situations of the records, of which the rarest are tried next.
    """

    action_counts: Counter[PlanAction] = field(default_factory=Counter)
    """
    How many steps of each action the plans of the records hold.
    """

    user_turns: set[str] = field(default_factory=set)
    """
    The user's turns of the records, so that none is written twice.
    """

    token_counts: list[int] = field(default_factory=list)
    """
    The tokens of each record.
    """

    map_count: int = 0
    """
    How many maps the records come from.
    """

    skipped_duplicate_house_count: int = 0
    """
    How many houses were skipped as copies of a house already exported.
    """

    over_budget_record_count: int = 0
    """
    How many verified records were left out for having too many tokens.
    """

    def write_record(
        self, *, record: ExportedRecord, episode: GeneratedEpisode
    ) -> None:
        """
        Write the record and count what its episode holds.

        :param record: The record to write.
        :param episode: The episode the record holds.
        """
        self.output.write(f"{record.text}\n")
        self.user_turns.add(record.user_turn)
        self.token_counts.append(record.token_count)
        self.kind_balance.counts.update(episode.command_kinds)
        self.situation_balance.counts[episode.context.situation] += 1
        self.action_counts.update(step.action_name for step in episode.plan.steps)

    def summarize(self) -> SplitSummary:
        """
        :return: What was written, with every command kind, situation and action
            counted, so that a missing one shows as zero.
        """
        return SplitSummary(
            map_count=self.map_count,
            skipped_duplicate_house_count=self.skipped_duplicate_house_count,
            record_count=len(self.token_counts),
            over_budget_record_count=self.over_budget_record_count,
            mean_token_count=sum(self.token_counts) / max(len(self.token_counts), 1),
            maximum_token_count=max(self.token_counts, default=0),
            command_kind_counts={
                kind.value: self.kind_balance.counts[kind] for kind in CommandKind
            },
            situation_counts={
                situation.value: self.situation_balance.counts[situation]
                for situation in SituationKind
            },
            action_counts={
                action.value: self.action_counts[action] for action in PlanAction
            },
        )


# %% exporter
@dataclass(kw_only=True)
class DatasetExporter:
    """
    Generates, verifies and writes the records of a dataset, balanced over command
    kinds and situations within each file.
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

    perturber: SituationPerturber = field(default_factory=SituationPerturber)
    """
    Builds episode states from each scene.
    """

    generator: EpisodeGenerator = field(default_factory=EpisodeGenerator)
    """
    Generates instructions and plans from episode states.
    """

    formatter: SingleTurnMapPromptFormatter = field(
        default_factory=SingleTurnMapPromptFormatter
    )
    """
    Formats generated episodes into chat records.
    """

    verifier: PlanVerifier = field(default_factory=PlanVerifier)
    """
    Verifies formatted plans before writing them.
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
        Write the records of every split and the manifest into the output directory.
        A house is exported at most once, in the first split that holds it.

        :return: The manifest that was written.
        :raises UnverifiedOraclePlan: If a formatted record fails verification.
        """
        self.configuration.output_directory.mkdir(parents=True, exist_ok=True)
        exported_house_digests: set[str] = set()
        manifest = DatasetManifest(
            train=self.export_houses(
                house_file=ProcthorHouseFile.TRAIN,
                file_name=OutputFileName.TRAIN,
                exported_house_digests=exported_house_digests,
            ),
            validation=self.export_houses(
                house_file=ProcthorHouseFile.VALIDATION,
                file_name=OutputFileName.VALIDATION,
                exported_house_digests=exported_house_digests,
            ),
            test=self.export_houses(
                house_file=ProcthorHouseFile.TEST,
                file_name=OutputFileName.TEST,
                exported_house_digests=exported_house_digests,
            ),
            test_out_of_distribution=self.export_split(
                file_name=OutputFileName.TEST_OUT_OF_DISTRIBUTION,
                sources=self.out_of_distribution_sources,
                records_per_map=self.configuration.records_per_out_of_distribution_map,
                exported_house_digests=exported_house_digests,
            ),
        )
        (self.configuration.output_directory / OutputFileName.MANIFEST).write_text(
            json.dumps(to_json(manifest), indent=2) + "\n"
        )
        return manifest

    def export_houses(
        self,
        *,
        house_file: ProcthorHouseFile,
        file_name: OutputFileName,
        exported_house_digests: set[str],
    ) -> SplitSummary:
        """
        :param house_file: The archive file of the split.
        :param file_name: The file to write in the output directory.
        :param exported_house_digests: The houses exported so far, which this split
            adds to.
        :return: What was written for the houses of the archive file, up to the
            configured limit.
        """
        return self.export_split(
            file_name=file_name,
            sources=itertools.islice(
                MeshlessProcthorWorldSource.read_houses(
                    file_path=self.configuration.house_directory / house_file
                ),
                self.configuration.house_limit,
            ),
            records_per_map=self.configuration.records_per_house,
            exported_house_digests=exported_house_digests,
        )

    def export_split(
        self,
        *,
        file_name: OutputFileName,
        sources: Iterable[WorldSource],
        records_per_map: int,
        exported_house_digests: set[str],
    ) -> SplitSummary:
        """
        Write unique records of maps to one file, skipping houses already exported.

        :param file_name: The file to write in the output directory.
        :param sources: The maps. Each gets its own generator seed from the
            configuration's seed, the file and its position.
        :param records_per_map: How many records each map should get.
        :param exported_house_digests: The houses exported so far, which this split
            adds to.
        :return: What was written.
        """
        with (self.configuration.output_directory / file_name).open("w") as output:
            records = SplitRecords(
                output=output,
                kind_balance=ChoiceBalance(
                    weights=self.configuration.command_kind_weights
                ),
                situation_balance=ChoiceBalance(
                    weights=self.configuration.situation_weights
                ),
            )
            for index, source in enumerate(sources):
                if isinstance(source, MeshlessProcthorWorldSource):
                    digest = hashlib.sha256(
                        json.dumps(source.house, sort_keys=True).encode()
                    ).hexdigest()
                    if digest in exported_house_digests:
                        records.skipped_duplicate_house_count += 1
                        continue
                    exported_house_digests.add(digest)
                records.map_count += 1
                self.export_map(
                    scene=GeneralPurposeServiceRobotScene.from_world(
                        world=source.create_world()
                    ),
                    random_number_generator=Random(
                        f"{self.configuration.seed}:{file_name}:{index}"
                    ),
                    records_per_map=records_per_map,
                    records=records,
                )
        return records.summarize()

    def export_map(
        self,
        *,
        scene: GeneralPurposeServiceRobotScene,
        random_number_generator: Random,
        records_per_map: int,
        records: SplitRecords,
    ) -> None:
        """
        Write records of one map, each from the rarest situation the map allows.

        :param scene: The map.
        :param random_number_generator: Chooses the situations and the episodes.
        :param records_per_map: How many records the map should get.
        :param records: What the file holds so far, which the records are added to.
        """
        written = 0
        for _ in range(records_per_map * self.configuration.attempts_per_record):
            if written >= records_per_map:
                return
            episode = self.generate_rarest_episode(
                scene=scene,
                random_number_generator=random_number_generator,
                records=records,
            )
            if episode is None:
                continue
            record = self.format_record(episode=episode)
            if record.user_turn in records.user_turns:
                continue
            if record.token_count > self.configuration.token_budget:
                records.over_budget_record_count += 1
                continue
            records.write_record(record=record, episode=episode)
            written += 1

    def generate_rarest_episode(
        self,
        *,
        scene: GeneralPurposeServiceRobotScene,
        random_number_generator: Random,
        records: SplitRecords,
    ) -> GeneratedEpisode | None:
        """
        :param scene: The map.
        :param random_number_generator: Chooses the situation and the episode.
        :param records: What the file holds so far.
        :return: An episode of the rarest situation and command kinds the map allows,
            or none if the map allows none in any situation.
        """
        for situation in records.situation_balance.order_rarest_first(
            options=list(SituationKind),
            random_number_generator=random_number_generator,
        ):
            context = self.perturber.build_episode_context(
                scene=scene,
                situation=situation,
                random_number_generator=random_number_generator,
            )
            if context is None:
                continue
            episode = self.generator.generate_episode(
                context=context,
                random_number_generator=random_number_generator,
                kind_balance=records.kind_balance,
            )
            if episode is not None:
                return episode
        return None

    def format_record(self, *, episode: GeneratedEpisode) -> ExportedRecord:
        """
        :param episode: The episode the record holds.
        :return: One training record as text and its token count.
        :raises UnverifiedOraclePlan: If the formatted record fails verification.
        """
        context = episode.context
        formatted_episode = self.formatter.format_episode(episode=episode)
        user_turn = next(
            message.content
            for message in formatted_episode.messages
            if message.role is ChatRole.USER
        )
        plan_text = formatted_episode.messages[-1].content
        parsed_plan = InstructionPlan.from_python_text(text=plan_text)
        result = self.verifier.verify_plan(
            plan_text=plan_text,
            scene=context.scene,
            truth_state=context.truth_state,
            goals=episode.goals,
            revealed_entity_identifiers=formatted_episode.revealed_entity_identifiers,
        )
        if not result.is_verified or parsed_plan != episode.plan:
            raise UnverifiedOraclePlan(plan_text=plan_text, result=result)
        return ExportedRecord(
            user_turn=user_turn,
            text=formatted_episode.to_record_text(),
            token_count=len(
                self.tokenizer.tokenize(
                    formatted_episode.to_chatml_text().encode(),
                    add_bos=False,
                    special=True,
                )
            ),
        )

    @classmethod
    def run_from_command_line(cls) -> None:
        """
        Export the dataset the command line flags describe.
        """
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(ExporterFlag.HOUSE_DIRECTORY, type=Path, required=True)
        parser.add_argument(ExporterFlag.OUTPUT_DIRECTORY, type=Path, required=True)
        parser.add_argument(ExporterFlag.TOKENIZER_MODEL_PATH, type=Path, required=True)
        parser.add_argument(ExporterFlag.RECORDS_PER_HOUSE, type=int)
        parser.add_argument(ExporterFlag.RECORDS_PER_OUT_OF_DISTRIBUTION_MAP, type=int)
        parser.add_argument(ExporterFlag.HOUSE_LIMIT, type=int)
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
