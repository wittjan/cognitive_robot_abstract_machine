"""
Generating episodes, formatting them and exporting them as a dataset.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from pathlib import Path
from random import Random

import pytest
from cramspeech.plan_dataset.exporter import (
    DatasetExportConfiguration,
    DatasetExporter,
    ProcthorHouseFile,
)
from cramspeech.plan_dataset.formatting import (
    ChatMessage,
    ChatMessageKey,
    ChatRecordKey,
    ChatRole,
    SingleTurnMapPromptFormatter,
)
from cramspeech.plan_dataset.generator import EpisodeGenerator
from cramspeech.plan_dataset.manifest import (
    DatasetManifest,
    OutputFileName,
    SplitSummary,
)
from cramspeech.plan_dataset.plan_language import (
    InstructionPlan,
    PersonName,
    PickUpStep,
    PlanAction,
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
    PersonGesture,
    PersonPosture,
    PersonState,
    SituationKind,
    SituationPerturber,
)
from cramspeech.plan_dataset.templates import (
    ChoiceBalance,
    CommandKind,
    CommandTemplateRegistry,
    CommandWriter,
    NoFocus,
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
    The identifiers in the user's turn are the identifiers the context counts as
    revealed, which the verifier lets a plan name.
    """
    episode = EpisodeGenerator().generate_episode(
        context=house_context,
        random_number_generator=Random(0),
        kind_balance=ChoiceBalance(),
    )
    assert episode is not None

    formatted_episode = SingleTurnMapPromptFormatter().format_episode(episode=episode)

    user_turn = formatted_episode.messages[1].content
    assert (
        frozenset(re.findall(r"[a-z_]+_\d+", user_turn))
        == house_context.revealed_entity_identifiers
    )


# %% export
def export(*, output_directory: Path, token_budget: int = 2048) -> DatasetManifest:
    """
    :return: The manifest of an export of the fixture houses and the other maps, counted
        by a tokenizer that counts words. The training archive file holds the first
        house twice, and the validation and test files both hold the second house.
    """
    first_house, second_house = HouseFile.HANDMADE_HOUSES.read_text().splitlines()
    houses_per_file = {
        ProcthorHouseFile.TRAIN: (first_house, first_house),
        ProcthorHouseFile.VALIDATION: (second_house,),
        ProcthorHouseFile.TEST: (second_house,),
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    for house_file, houses in houses_per_file.items():
        with gzip.open(output_directory / house_file, "wt") as archive:
            archive.write("".join(f"{house}\n" for house in houses))
    configuration = DatasetExportConfiguration(
        house_directory=output_directory,
        output_directory=output_directory,
        tokenizer_model_path=Path("not_read.gguf"),
        records_per_house=4,
        records_per_out_of_distribution_map=4,
        token_budget=token_budget,
    )
    exporter = DatasetExporter(configuration=configuration)
    exporter.tokenizer = LanguageModelCountingWords()
    return exporter.export_dataset()


def summaries_by_file(
    *, manifest: DatasetManifest
) -> dict[OutputFileName, SplitSummary]:
    """
    :return: The summary of each file of records.
    """
    return {
        OutputFileName.TRAIN: manifest.train,
        OutputFileName.VALIDATION: manifest.validation,
        OutputFileName.TEST: manifest.test,
        OutputFileName.TEST_OUT_OF_DISTRIBUTION: manifest.test_out_of_distribution,
    }


def read_records(*, path: Path) -> list[list[dict[str, str]]]:
    """
    :return: The messages of each record of a file of records.
    """
    return [
        json.loads(line)[ChatRecordKey.MESSAGES]
        for line in path.read_text().splitlines()
    ]


def test_every_exported_record_is_a_verified_plan_on_what_its_prompt_shows(
    tmp_path: Path,
) -> None:
    """
    Each record ends in a plan that parses back to the same text and names only
    identifiers the user's turn prints.
    """
    manifest = export(output_directory=tmp_path)

    for file_name in summaries_by_file(manifest=manifest):
        for messages in read_records(path=tmp_path / file_name):
            user_turn = messages[1][ChatMessageKey.CONTENT]
            plan_text = messages[-1][ChatMessageKey.CONTENT]
            plan = InstructionPlan.from_python_text(text=plan_text)
            assert plan.to_python_text() == plan_text
            assert set(re.findall(r"[a-z_]+_\d+", plan_text)) <= set(
                re.findall(r"[a-z_]+_\d+", user_turn)
            )


def test_the_manifest_counts_what_was_written(tmp_path: Path) -> None:
    """
    The manifest holds, for each file, the number of records, their tokens as the
    tokenizer counts them in the ChatML text, and the steps of each action.
    """
    manifest = export(output_directory=tmp_path)

    for file_name, summary in summaries_by_file(manifest=manifest).items():
        records = read_records(path=tmp_path / file_name)
        token_counts = [
            len(
                "".join(
                    ChatMessage(
                        role=ChatRole(message[ChatMessageKey.ROLE]),
                        content=message[ChatMessageKey.CONTENT],
                    ).to_chatml_text()
                    for message in messages
                ).split()
            )
            for messages in records
        ]
        action_counts = Counter(
            step.action_name
            for messages in records
            for step in InstructionPlan.from_python_text(
                text=messages[-1][ChatMessageKey.CONTENT]
            ).steps
        )
        assert summary.record_count == len(records)
        assert summary.maximum_token_count == max(token_counts, default=0)
        assert summary.mean_token_count == sum(token_counts) / max(len(records), 1)
        assert summary.action_counts == {
            action.value: action_counts[action] for action in PlanAction
        }
        assert sum(summary.situation_counts.values()) == len(records)
    assert json.loads((tmp_path / OutputFileName.MANIFEST).read_text()) == to_json(
        manifest
    )


def test_no_house_is_exported_twice_and_no_record_is_written_twice(
    tmp_path: Path,
) -> None:
    """
    A house is exported only in the first split that holds it, once, and no file holds
    the same user's turn twice.
    """
    manifest = export(output_directory=tmp_path)

    assert (manifest.train.map_count, manifest.train.skipped_duplicate_house_count) == (
        1,
        1,
    )
    assert (
        manifest.validation.map_count,
        manifest.validation.skipped_duplicate_house_count,
    ) == (1, 0)
    assert (manifest.test.map_count, manifest.test.skipped_duplicate_house_count) == (
        0,
        1,
    )
    for file_name in summaries_by_file(manifest=manifest):
        user_turns = [
            messages[1][ChatMessageKey.CONTENT]
            for messages in read_records(path=tmp_path / file_name)
        ]
        assert len(user_turns) == len(set(user_turns))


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


def test_records_over_the_token_budget_are_counted_and_left_out(
    tmp_path: Path,
) -> None:
    """
    A record is gated on its token count, so a budget no record meets leaves every file
    empty and counts what it left out.
    """
    manifest = export(output_directory=tmp_path, token_budget=1)

    for summary in summaries_by_file(manifest=manifest).values():
        assert summary.record_count == 0
        assert summary.over_budget_record_count >= summary.map_count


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
            context=context,
            random_number_generator=Random(seed),
            kind_balance=ChoiceBalance(),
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
        assert command is not None
        pick_step = next(
            step
            for plan in command.plans
            for step in plan.steps
            if isinstance(step, PickUpStep)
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


def test_every_location_phrase_names_one_location_and_no_object(
    house_scenes: list[GeneralPurposeServiceRobotScene],
    kitchen_scene: GeneralPurposeServiceRobotScene,
    apartment_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    On every fixture map, no two locations share the words a person names them with, and
    no object is called by those words.
    """
    for scene in (*house_scenes, kitchen_scene, apartment_scene):
        context = SituationPerturber().build_episode_context(
            scene=scene,
            situation=SituationKind.CLEAN_MAP,
            random_number_generator=Random(0),
        )
        assert context is not None
        phrases = list(
            CommandWriter(
                context=context, random_number_generator=Random(0)
            ).location_phrases.values()
        )

        assert len(set(phrases)) == len(phrases)
        assert set(phrases).isdisjoint(
            scene_object.label for scene_object in context.scene.objects
        )


def test_indefinite_noun_phrase_omits_article_for_plural_and_uncountable_nouns() -> (
    None
):
    """
    Uncountable and plural nouns appear without an indefinite article.
    """
    assert CommandWriter.write_indefinite_noun_phrase(label="boots") == "boots"
    assert CommandWriter.write_indefinite_noun_phrase(label="bread") == "bread"
    assert CommandWriter.write_indefinite_noun_phrase(label="apple") == "an apple"


# %% the commands of the official generator
def test_every_spoken_person_description_names_exactly_the_people_it_describes() -> (
    None
):
    """
    The words the commands use for the people of a gesture or posture, singular and
    plural, name a person exactly when the person has that gesture or posture.
    """
    people = [
        PersonState(name=f"guest_{index}", location="kitchen_1", gesture=gesture)
        for index, gesture in enumerate(PersonGesture)
    ] + [
        PersonState(name=f"seated_{index}", location="kitchen_1", posture=posture)
        for index, posture in enumerate(PersonPosture)
    ]
    described = [
        (description, lambda person, gesture=gesture: person.gesture is gesture)
        for gesture, description in PersonState.gesture_descriptions.items()
    ] + [
        (description, lambda person, posture=posture: person.posture is posture)
        for posture, description in PersonState.posture_descriptions.items()
    ]

    for description, describes in described:
        for words in (description.singular, description.plural):
            assert [
                person
                for person in people
                if person.matches_descriptor(descriptor=words)
            ] == [person for person in people if describes(person)]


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
        command is not None
        and InstructionPlan(commands=command.plans).to_python_text() == expected_plan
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
    kind_balance: ChoiceBalance[CommandKind] = ChoiceBalance()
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
            context=context,
            random_number_generator=random_number_generator,
            kind_balance=kind_balance,
        )
        if episode is not None:
            episodes.append(episode)
            kind_balance.counts.update(episode.command_kinds)

    assert {kind for episode in episodes for kind in episode.command_kinds} == set(
        CommandKind
    )
    assert {episode.context.situation for episode in episodes} == set(SituationKind)
    assert {episode.utterance_style for episode in episodes} == set(UtteranceStyle)
    assert {len(episode.plan.commands) for episode in episodes} == {1, 2, 3}
    for episode in episodes:
        context = episode.context
        floors = {floor.identifier for floor in context.scene.floors}
        named_identifiers = frozenset().union(*episode.named_entity_identifiers)
        assert len(episode.named_entity_identifiers) == len(episode.plan.commands)
        assert context.changed_entity_identifier in (named_identifiers | {None})
        assert not {
            identifier
            for identifier in named_identifiers
            if context.truth_state.object_locations.get(identifier) in floors
        }


# %% balance
@pytest.mark.parametrize(
    "rarest_kinds",
    [
        *(
            (kind,)
            for kind, template in CommandTemplateRegistry.templates.items()
            if template.needed_focus_type is NoFocus
            and kind is not CommandKind.CLOSE_LOCATION
        ),
        (CommandKind.GO_TO_LOCATION, CommandKind.FIND_DESCRIBED_PERSON),
        (CommandKind.GO_TO_LOCATION, CommandKind.MEET_NAMED_PERSON),
    ],
    ids=lambda kinds: "-".join(kinds),
)
def test_the_generator_starts_with_the_rarest_kinds(
    rarest_kinds: tuple[CommandKind, ...], household_context: EpisodeContext
) -> None:
    """
    An episode starts with the command kinds the dataset holds least, down to the
    follow-up.

    Closing is left out, since the household's clean map shows nothing open.
    """
    kind_balance = ChoiceBalance(
        counts=Counter({kind: 1 for kind in CommandKind if kind not in rarest_kinds})
    )

    episodes = [
        EpisodeGenerator().generate_episode(
            context=household_context,
            random_number_generator=Random(seed),
            kind_balance=kind_balance,
        )
        for seed in range(10)
    ]

    assert [
        episode.command_kinds[: len(rarest_kinds)]
        for episode in episodes
        if episode is not None
    ] == [rarest_kinds] * len(episodes)


def test_a_choice_is_rarest_relative_to_its_weight() -> None:
    """
    A choice wanted three times as often comes first until it was made three times as
    often as the others.
    """
    balance = ChoiceBalance(
        counts=Counter({SituationKind.CLEAN_MAP: 5, SituationKind.OPEN_CONTAINER: 2}),
        weights={SituationKind.CLEAN_MAP: 3},
    )

    assert balance.order_rarest_first(
        options=[SituationKind.OPEN_CONTAINER, SituationKind.CLEAN_MAP],
        random_number_generator=Random(0),
    ) == [SituationKind.CLEAN_MAP, SituationKind.OPEN_CONTAINER]
