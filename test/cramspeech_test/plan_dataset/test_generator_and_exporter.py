"""
Generating episodes, formatting them and exporting them as a dataset.
"""

from __future__ import annotations

from dataclasses import replace
import json
import re
from pathlib import Path
from random import Random

import pytest
from cramspeech.plan_dataset.exceptions import TokenBudgetExceeded
from cramspeech.plan_dataset.exporter import (
    DatasetExportConfiguration,
    DatasetExporter,
    OutputFileName,
)
from cramspeech.plan_dataset.formatting import (
    ChatMessage,
    ChatMessageKey,
    ChatRecordKey,
    ChatRole,
    SingleTurnMapPromptFormatter,
)
from cramspeech.plan_dataset.generator import EpisodeGenerator
from cramspeech.plan_dataset.manifest import DatasetManifest
from cramspeech.plan_dataset.plan_language import (
    InstructionPlan,
    NavigateToLocationStep,
    PersonName,
    PickUpStep,
)
from cramspeech.plan_dataset.scene import (
    GeneralPurposeServiceRobotScene,
    RoomKind,
    SceneObject,
    ScenePlace,
    SceneRoom,
)
from cramspeech.plan_dataset.state import (
    EpisodeContext,
    GeneralPurposeServiceRobotState,
    PersonState,
    SituationKind,
    SituationPerturber,
)
from cramspeech.plan_dataset.templates import (
    BringMeObjectFromPlacementTemplate,
    CommandKind,
    CommandTemplate,
    UtteranceStyle,
)
from krrood.adapters.json_serializer import to_json

from ..dataset.dataset_files import HouseFile
from ..dataset.language_model_stand_ins import LanguageModelCountingWords


# %% spawning
def test_objects_are_spawned_on_furniture_that_does_not_open(
    kitchen_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    The kitchen environment holds no objects, so the perturber puts one to four on
    furniture that does not open.
    """
    context = SituationPerturber().build_episode_context(
        scene=kitchen_scene,
        situation=SituationKind.CLEAN_MAP,
        random_number_generator=Random(0),
    )

    assert 1 <= len(context.scene.objects) <= 4
    assert (
        not {scene_object.place_identifier for scene_object in context.scene.objects}
        & context.scene.openable_place_identifiers
    )


def test_the_map_hides_objects_inside_closed_containers(
    house_context: EpisodeContext,
) -> None:
    """
    Every container starts closed, so the map shows exactly the objects that do not lie
    in an openable place.
    """
    hidden = {
        identifier
        for identifier, place_identifier in house_context.truth_state.object_locations.items()
        if place_identifier in house_context.scene.openable_place_identifiers
    }
    assert hidden
    assert set(house_context.map_state.object_locations) == (
        set(house_context.truth_state.object_locations) - hidden
    )


# %% formatting
def test_the_prompt_prints_exactly_the_revealed_identifiers(
    house_context: EpisodeContext,
) -> None:
    """
    The identifiers in the user's turn are the identifiers the formatted episode counts
    as revealed.
    """
    episode = EpisodeGenerator().generate_episode(
        context=house_context, random_number_generator=Random(0)
    )

    formatted_episode = SingleTurnMapPromptFormatter().format_episode(episode=episode)

    user_turn = formatted_episode.messages[1].content
    assert (
        frozenset(re.findall(r"[a-z_]+_\d+", user_turn))
        == formatted_episode.revealed_entity_identifiers
    )


# %% export
def export(*, output_directory: Path, token_budget: int = 2048) -> DatasetManifest:
    """
    :return: The manifest of an export of the fixture houses and the other maps, counted
        by a tokenizer that counts words.
    """
    configuration = DatasetExportConfiguration(
        house_file=HouseFile.HANDMADE_HOUSES,
        output_directory=output_directory,
        tokenizer_model_path=Path("not_read.gguf"),
        records_per_house=4,
        token_budget=token_budget,
    )
    exporter = DatasetExporter(configuration=configuration)
    exporter.tokenizer = LanguageModelCountingWords()
    return exporter.export_dataset()


def test_every_exported_record_is_a_verified_plan_on_what_its_prompt_shows(
    tmp_path: Path,
) -> None:
    """
    Each record of the training file ends in a plan that parses back to the same text
    and names only identifiers the user's turn prints, or the operator.
    """
    manifest = export(output_directory=tmp_path)

    records = [
        json.loads(line)[ChatRecordKey.MESSAGES]
        for line in (tmp_path / OutputFileName.TRAIN).read_text().splitlines()
    ]
    assert len(records) == manifest.train.record_count
    for messages in records:
        user_turn = messages[1][ChatMessageKey.CONTENT]
        plan_text = messages[-1][ChatMessageKey.CONTENT]
        plan = InstructionPlan.from_python_text(text=plan_text)
        assert plan.to_python_text() == plan_text
        arguments = {
            value for step in plan.steps for value in step.keyword_arguments().values()
        }
        assert arguments <= set(re.findall(r"[a-z_]+_\d+", user_turn)) | {
            PersonName.OPERATOR
        }


def test_the_manifest_counts_what_was_written(tmp_path: Path) -> None:
    """
    The manifest holds the number of records of each file and the tokens of the longest
    record as the tokenizer counts them in the ChatML text.
    """
    manifest = export(output_directory=tmp_path)

    token_counts = []
    for file_name in (OutputFileName.TRAIN, OutputFileName.TEST_OUT_OF_DISTRIBUTION):
        for line in (tmp_path / file_name).read_text().splitlines():
            chatml_text = "".join(
                ChatMessage(
                    role=ChatRole(message[ChatMessageKey.ROLE]),
                    content=message[ChatMessageKey.CONTENT],
                ).to_chatml_text()
                for message in json.loads(line)[ChatRecordKey.MESSAGES]
            )
            token_counts.append(len(chatml_text.split()))
    assert max(token_counts) == max(
        manifest.train.maximum_token_count,
        manifest.test_out_of_distribution.maximum_token_count,
    )
    assert json.loads((tmp_path / OutputFileName.MANIFEST).read_text()) == to_json(
        manifest
    )


def test_a_second_export_is_byte_identical(tmp_path: Path) -> None:
    """
    The seeds come from the configuration and the position of the map, so exporting
    again writes the same files.
    """
    export(output_directory=tmp_path / "first")
    export(output_directory=tmp_path / "second")

    for file_name in OutputFileName:
        assert (tmp_path / "first" / file_name).read_bytes() == (
            tmp_path / "second" / file_name
        ).read_bytes()


def test_a_record_over_the_token_budget_stops_the_export(tmp_path: Path) -> None:
    """
    A record is gated on its token count, so a budget no record meets raises.
    """
    with pytest.raises(TokenBudgetExceeded):
        export(output_directory=tmp_path, token_budget=1)


# %% data quality regressions
def test_spawn_objects_only_uses_supporting_surfaces_and_never_trash_can_or_sink(
    kitchen_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    Objects spawned into an empty map only land on open furniture with supporting
    surfaces, never in a trash can or sink.
    """
    for seed in range(20):
        context = SituationPerturber().build_episode_context(
            scene=kitchen_scene,
            situation=SituationKind.CLEAN_MAP,
            random_number_generator=Random(seed),
        )
        place_by_identifier = {
            place.identifier: place for place in context.scene.furniture
        }
        for scene_object in context.scene.objects:
            assert (
                scene_object.place_identifier
                in context.scene.supporting_surface_place_identifiers
            )
            assert (
                scene_object.place_identifier
                not in context.scene.openable_place_identifiers
            )
            assert place_by_identifier[scene_object.place_identifier].label not in {
                "trash can",
                "sink",
            }


def test_go_to_location_never_targets_robot_location_or_synthetic_apartment(
    house_scenes: list[GeneralPurposeServiceRobotScene],
    apartment_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    Go-to-location commands never target the room the robot already stands in or the
    synthetic apartment room.
    """
    for scene in (house_scenes[1], apartment_scene):
        for seed in range(30):
            context = SituationPerturber().build_episode_context(
                scene=scene,
                situation=SituationKind.CLEAN_MAP,
                random_number_generator=Random(seed),
            )
            episode = EpisodeGenerator().generate_episode(
                context=context, random_number_generator=Random(seed)
            )
            if episode.command_kind is CommandKind.GO_TO_LOCATION:
                [navigate] = episode.plan.steps
                assert isinstance(navigate, NavigateToLocationStep)
                assert navigate.location_name != context.map_state.robot_location
                assert navigate.location_name != "apartment_1"


def test_bring_me_breaks_ties_to_first_listed_matching_object() -> None:
    """
    When several identical objects lie on the same place, the plan picks the first one
    listed while the goal accepts any of them.
    """
    scene = GeneralPurposeServiceRobotScene(
        rooms=(
            SceneRoom(identifier="kitchen_1", label="kitchen", kind=RoomKind.KITCHEN),
        ),
        furniture=(
            ScenePlace(
                identifier="counter_top_1",
                label="counter top",
                room_identifier="kitchen_1",
            ),
        ),
        floors=(
            ScenePlace(
                identifier="floor_1",
                label="floor",
                room_identifier="kitchen_1",
            ),
        ),
        objects=(
            SceneObject(
                identifier="apple_1",
                label="apple",
                place_identifier="counter_top_1",
            ),
            SceneObject(
                identifier="apple_2",
                label="apple",
                place_identifier="counter_top_1",
            ),
        ),
        openable_place_identifiers=frozenset(),
        supporting_surface_place_identifiers=frozenset({"counter_top_1"}),
    )
    state = GeneralPurposeServiceRobotState(
        robot_location="kitchen_1",
        held_object=None,
        object_locations={"apple_1": "counter_top_1", "apple_2": "counter_top_1"},
        open_containers=frozenset(),
        people=(PersonState(name=PersonName.OPERATOR, location="kitchen_1"),),
    )
    context = EpisodeContext(
        scene=scene,
        truth_state=state,
        map_state=state,
        situation=SituationKind.CLEAN_MAP,
    )
    template = BringMeObjectFromPlacementTemplate()
    for seed in range(20):
        command = template.write_command(
            context=context,
            utterance_style=UtteranceStyle.OFFICIAL,
            random_number_generator=Random(seed),
        )
        pick_step = next(
            step for step in command.plan.steps if isinstance(step, PickUpStep)
        )
        assert pick_step.object_name == "apple_1"


def test_indefinite_noun_phrase_omits_article_for_plural_and_uncountable_nouns() -> (
    None
):
    """
    Uncountable and plural nouns appear without an indefinite article.
    """
    assert CommandTemplate.write_indefinite_noun_phrase(label="boots") == "boots"
    assert CommandTemplate.write_indefinite_noun_phrase(label="bread") == "bread"
    assert CommandTemplate.write_indefinite_noun_phrase(label="apple") == "an apple"


def test_exporter_deduplicates_duplicate_houses_and_duplicate_records(
    tmp_path: Path,
) -> None:
    """
    Duplicate houses in a split are skipped and duplicate prompt records are not
    written.
    """
    house_line = HouseFile.HANDMADE_HOUSES.read_text().splitlines()[1]
    duplicate_house_file = tmp_path / "dup.jsonl"
    duplicate_house_file.write_text(f"{house_line}\n{house_line}\n")
    configuration = DatasetExportConfiguration(
        house_file=duplicate_house_file,
        output_directory=tmp_path / "out",
        tokenizer_model_path=Path("not_read.gguf"),
        records_per_house=4,
    )
    exporter = DatasetExporter(configuration=configuration)
    exporter.tokenizer = LanguageModelCountingWords()
    manifest = exporter.export_dataset()

    assert manifest.train.record_count <= 4
    records = [
        json.loads(line)[ChatRecordKey.MESSAGES]
        for line in (tmp_path / "out" / OutputFileName.TRAIN).read_text().splitlines()
    ]
    user_turns = [messages[1][ChatMessageKey.CONTENT] for messages in records]
    assert len(user_turns) == len(set(user_turns))
