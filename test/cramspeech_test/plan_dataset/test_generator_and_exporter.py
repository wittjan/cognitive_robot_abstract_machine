"""
Generating episodes, formatting them and exporting them as a dataset.
"""

from __future__ import annotations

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
    PersonDescriptorConstraint,
    PersonPosture,
    PersonState,
    SituationKind,
    SituationPerturber,
)
from cramspeech.plan_dataset.templates import (
    CommandKind,
    CommandWriter,
    UtteranceStyle,
)
from krrood.adapters.json_serializer import to_json

from ..dataset.dataset_files import HouseFile
from ..dataset.language_model_stand_ins import LanguageModelCountingWords
from .test_verifier import COMMAND_PLAN_EXAMPLES, CommandPlanExample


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
    assert episode is not None

    formatted_episode = SingleTurnMapPromptFormatter().format_episode(episode=episode)

    user_turn = formatted_episode.messages[1].content
    assert (
        frozenset(re.findall(r"[a-z_]+_\d+", user_turn))
        | house_context.spoken_person_names(instruction=episode.instruction)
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
    and names only identifiers the user's turn prints.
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
        assert set(re.findall(r"[a-z_]+_\d+", plan_text)) <= set(
            re.findall(r"[a-z_]+_\d+", user_turn)
        )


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


def test_no_command_names_the_synthetic_apartment_room(
    apartment_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    No command names the synthetic room of a map without rooms.
    """
    for seed in range(30):
        context = SituationPerturber().build_episode_context(
            scene=apartment_scene,
            situation=SituationKind.CLEAN_MAP,
            random_number_generator=Random(seed),
        )
        assert context is not None
        episode = EpisodeGenerator().generate_episode(
            context=context, random_number_generator=Random(seed)
        )
        if episode is not None:
            assert RoomKind.APARTMENT not in episode.instruction.casefold()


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
        seat_place_identifiers=frozenset(),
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
    for seed in range(20):
        command = EpisodeGenerator().write_command(
            writer=CommandWriter(context=context, random_number_generator=Random(seed)),
            kinds=(CommandKind.BRING_ME_OBJECT_FROM_PLACEMENT,),
        )
        pick_step = next(
            step for step in command.plan.steps if isinstance(step, PickUpStep)
        )
        assert pick_step.object_name == "apple_1"


def test_furniture_sharing_its_label_with_an_object_in_its_room_is_not_named() -> None:
    """
    Furniture whose label an object in the same room shares has no words a person could
    name it by without ambiguity.
    """
    scene = GeneralPurposeServiceRobotScene(
        rooms=(
            SceneRoom(
                identifier="living_room_1",
                label="living room",
                kind=RoomKind.LIVING_ROOM,
            ),
        ),
        furniture=(
            ScenePlace(
                identifier="box_1",
                label="box",
                room_identifier="living_room_1",
            ),
        ),
        floors=(
            ScenePlace(
                identifier="floor_1",
                label="floor",
                room_identifier="living_room_1",
            ),
        ),
        objects=(
            SceneObject(
                identifier="box_2",
                label="box",
                place_identifier="floor_1",
            ),
        ),
        openable_place_identifiers=frozenset(),
        supporting_surface_place_identifiers=frozenset(),
        seat_place_identifiers=frozenset(),
    )

    state = GeneralPurposeServiceRobotState(
        robot_location="living_room_1",
        held_object=None,
        object_locations={"box_2": "floor_1"},
        open_containers=frozenset(),
        people=(PersonState(name=PersonName.OPERATOR, location="living_room_1"),),
    )
    writer = CommandWriter(
        context=EpisodeContext(
            scene=scene,
            truth_state=state,
            map_state=state,
            situation=SituationKind.CLEAN_MAP,
        ),
        random_number_generator=Random(0),
    )

    assert writer.location_phrases == {"living_room_1": "living room"}


def test_indefinite_noun_phrase_omits_article_for_plural_and_uncountable_nouns() -> (
    None
):
    """
    Uncountable and plural nouns appear without an indefinite article.
    """
    assert CommandWriter.write_indefinite_noun_phrase(label="boots") == "boots"
    assert CommandWriter.write_indefinite_noun_phrase(label="bread") == "bread"
    assert CommandWriter.write_indefinite_noun_phrase(label="apple") == "an apple"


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


# %% the commands of the official generator
def test_every_spoken_person_description_parses_back_to_what_it_describes() -> None:
    """
    The words the commands use for the people of a gesture or posture, singular and
    plural, are read back as exactly that gesture or posture.
    """
    described = [
        (description, PersonDescriptorConstraint(gesture=gesture))
        for gesture, description in CommandWriter.gesture_descriptions.items()
    ] + [
        (description, PersonDescriptorConstraint(posture=posture))
        for posture, description in CommandWriter.posture_descriptions.items()
    ]

    for description, constraint in described:
        for words in (description.singular, description.plural):
            assert PersonState.parse_descriptor_constraints(descriptor=words) == (
                constraint
            )


@pytest.mark.parametrize(
    "example",
    [example for example in COMMAND_PLAN_EXAMPLES if example.official_templates],
    ids=lambda example: example.instruction,
)
def test_the_generator_writes_the_hand_written_plan_of_each_official_command(
    example: CommandPlanExample, household_context: EpisodeContext
) -> None:
    """
    Composed from the official templates of a hand-written example, the generator
    writes, for some choice of what the command names, exactly the hand-written plan.
    """
    kinds = tuple(CommandKind(template) for template in example.official_templates)
    expected_plan = "\n".join(example.plan)

    written_plans = (
        EpisodeGenerator().write_command(
            writer=CommandWriter(
                context=household_context, random_number_generator=Random(seed)
            ),
            kinds=kinds,
        )
        for seed in range(3000)
    )

    assert any(
        command is not None and command.plan.to_python_text() == expected_plan
        for command in written_plans
    )


@pytest.mark.parametrize(
    ("situation", "misplaced_object_count"),
    [
        (SituationKind.CLEAN_MAP, 0),
        (SituationKind.OPEN_CONTAINER, 0),
        (SituationKind.STALE_OBJECT_LOCATION, 1),
        (SituationKind.UNMAPPED_OBJECT, 1),
    ],
)
def test_a_situation_changes_only_what_it_names(
    situation: SituationKind,
    misplaced_object_count: int,
    house_scenes: list[GeneralPurposeServiceRobotScene],
) -> None:
    """
    The map shows every object the robot could see where it truly is, except the one
    object a stale or unmapped situation moves or leaves out.

    Only an open container situation opens a container, in the truth and the map alike,
    and no map shows a guest.
    """
    context = SituationPerturber().build_episode_context(
        scene=house_scenes[0],
        situation=situation,
        random_number_generator=Random(0),
    )
    assert context is not None

    visible_in_truth = SituationPerturber.observe_truth(
        scene=context.scene, truth_state=context.truth_state
    ).object_locations
    misplaced = {
        identifier
        for identifier, place in visible_in_truth.items()
        if context.map_state.object_locations.get(identifier) != place
    }
    assert len(misplaced) == misplaced_object_count
    assert context.map_state.open_containers == context.truth_state.open_containers
    assert bool(context.truth_state.open_containers) == (
        situation is SituationKind.OPEN_CONTAINER
    )
    assert [person.name for person in context.map_state.people] == [PersonName.OPERATOR]
    assert (context.changed_entity_identifier is None) == (
        situation is SituationKind.CLEAN_MAP
    )


def test_guests_wait_where_people_stay_in_the_posture_the_place_suits(
    house_scenes: list[GeneralPurposeServiceRobotScene],
    kitchen_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    Guests stand in rooms and at surfaces, sit on seats and lie on beds, and never wait
    at a trash can or an appliance.
    """
    seen_postures = set()
    for scene in (*house_scenes, kitchen_scene):
        rooms = {room.identifier for room in scene.rooms}
        for seed in range(20):
            context = SituationPerturber().build_episode_context(
                scene=scene,
                situation=SituationKind.CLEAN_MAP,
                random_number_generator=Random(seed),
            )
            assert context is not None
            for person in context.truth_state.people[1:]:
                assert person.location in rooms | scene.person_place_identifiers
                if person.location in scene.seat_place_identifiers:
                    expected_posture = PersonPosture.SITTING
                elif person.location in scene.bed_place_identifiers:
                    expected_posture = PersonPosture.LAYING
                else:
                    expected_posture = PersonPosture.STANDING
                assert person.posture is expected_posture
                seen_postures.add(person.posture)

    assert seen_postures == set(PersonPosture)


def test_random_episodes_cover_every_command_kind_situation_and_style(
    house_scenes: list[GeneralPurposeServiceRobotScene],
    kitchen_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    Three hundred episodes on the fixture houses and the kitchen environment use every
    template, situation and wording, and chain one to three commands.

    Each names the entity its situation changed, and none fetches an object from the
    floor.
    """
    scenes = (*house_scenes, kitchen_scene)
    random_number_generator = Random(0)
    episodes = []
    for index in range(300):
        context = SituationPerturber().build_episode_context(
            scene=scenes[index % len(scenes)],
            situation=random_number_generator.choice(list(SituationKind)),
            random_number_generator=random_number_generator,
        )
        if context is None:
            continue
        episode = EpisodeGenerator().generate_episode(
            context=context, random_number_generator=random_number_generator
        )
        if episode is not None:
            episodes.append(episode)

    assert {kind for episode in episodes for kind in episode.command_kinds} == set(
        CommandKind
    )
    assert {episode.context.situation for episode in episodes} == set(SituationKind)
    assert {episode.utterance_style for episode in episodes} == set(UtteranceStyle)
    assert {len(episode.plan.commands) for episode in episodes} == {1, 2, 3}
    for episode in episodes:
        context = episode.context
        floors = {floor.identifier for floor in context.scene.floors}
        assert context.changed_entity_identifier in (
            episode.referenced_entity_identifiers | {None}
        )
        assert not {
            identifier
            for identifier in episode.referenced_entity_identifiers
            if context.truth_state.object_locations.get(identifier) in floors
        }
