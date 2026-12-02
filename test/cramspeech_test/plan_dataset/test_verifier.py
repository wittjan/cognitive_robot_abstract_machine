"""
Verifying plans against the truth of a map and against what its prompt shows.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random

import pytest
from cramspeech.plan_dataset.plan_language import (
    PlanStep,
    CloseStep,
    CountObjectsStep,
    CountPeopleStep,
    FindObjectStep,
    FindOutStep,
    FindPersonStep,
    FollowStep,
    GiveStep,
    GuideStep,
    NavigateToLocationStep,
    NavigateToPersonStep,
    ObjectSuperlative,
    OpenStep,
    PersonFeature,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanKeyword,
    SayStep,
    SayToken,
)
from cramspeech.plan_dataset.scene import (
    GeneralPurposeServiceRobotScene,
    RoomKind,
    SceneObject,
    ScenePlace,
    SceneReader,
    SceneRoom,
)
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
from cramspeech.plan_dataset.verifier import (
    GoalSpecification,
    PlanVerifier,
    VerificationFailureKind,
)
from typing_extensions import Any

from ..dataset.dataset_files import CommandPlanFile
from .conftest import HouseholdScenario


# %% preconditions
def test_giving_an_object_the_robot_does_not_hold_fails(
    house_context: EpisodeContext,
) -> None:
    """
    The robot starts with an empty hand, so giving an object before picking it up fails
    at the give.
    """
    give = GiveStep(
        object_name=house_context.visible_objects[0].identifier,
        person_name=PersonName.OPERATOR,
    )

    result = PlanVerifier().verify_plan(
        plan_text=give.render_call(),
        scene=house_context.scene,
        truth_state=house_context.truth_state,
        map_state=house_context.map_state,
        goals=(),
        revealed_entity_identifiers=house_context.revealed_entity_identifiers,
    )

    assert result.failure_kind is VerificationFailureKind.NOT_HOLDING_OBJECT
    assert result.failed_step_text == give.render_call()


def test_picking_up_an_object_away_from_its_place_fails(
    house_context: EpisodeContext,
) -> None:
    """
    The robot starts in a room, not at the place of the object.
    """
    pick_up = PickUpStep(object_name=house_context.visible_objects[0].identifier)

    result = PlanVerifier().verify_plan(
        plan_text=pick_up.render_call(),
        scene=house_context.scene,
        truth_state=house_context.truth_state,
        map_state=house_context.map_state,
        goals=(),
        revealed_entity_identifiers=house_context.revealed_entity_identifiers,
    )

    assert result.failure_kind is VerificationFailureKind.WRONG_LOCATION


# %% anti-clairvoyance
def test_naming_an_identifier_the_prompt_did_not_show_fails(
    house_context: EpisodeContext,
) -> None:
    """
    A navigation to a place that exists but is not among the revealed identifiers fails
    before it runs.
    """
    place_identifier = house_context.scene.furniture[0].identifier
    navigate = NavigateToLocationStep(location_name=place_identifier)

    result = PlanVerifier().verify_plan(
        plan_text=navigate.render_call(),
        scene=house_context.scene,
        truth_state=house_context.truth_state,
        map_state=house_context.map_state,
        goals=(),
        revealed_entity_identifiers=house_context.revealed_entity_identifiers
        - {place_identifier},
    )

    assert result.failure_kind is VerificationFailureKind.UNREVEALED_ENTITY


def test_picking_up_an_object_from_a_closed_container_fails(
    house_context: EpisodeContext,
) -> None:
    """
    Even if an identifier were revealed, picking up from an unopened container fails
    because the container is closed.
    """
    [hidden_identifier] = [
        identifier
        for identifier, place_identifier in house_context.truth_state.object_locations.items()
        if place_identifier in house_context.scene.openable_place_identifiers
    ][:1]
    container_identifier = house_context.truth_state.object_locations[hidden_identifier]
    plan_text = "\n".join(
        [
            NavigateToLocationStep(location_name=container_identifier).render_call(),
            PickUpStep(object_name=hidden_identifier).render_call(),
        ]
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=house_context.scene,
        truth_state=house_context.truth_state,
        map_state=house_context.map_state,
        goals=(),
        revealed_entity_identifiers=house_context.revealed_entity_identifiers
        | {hidden_identifier},
    )

    assert result.failure_kind is VerificationFailureKind.CONTAINER_CLOSED


def test_picking_up_by_an_identifier_the_map_places_elsewhere_fails(
    household: HouseholdScenario,
) -> None:
    """
    The mug has moved from the kitchen table to the shelf since the map was made, so the
    robot at the shelf cannot know that the mug it would pick up is ``mug_1``.
    """
    plan_text = "\n".join(
        [
            NavigateToLocationStep(location_name="shelf_1").render_call(),
            PickUpStep(object_name="mug_1").render_call(),
        ]
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=replace(
            household.truth_state,
            object_locations=household.truth_state.object_locations
            | {"mug_1": "shelf_1"},
        ),
        map_state=household.map_state,
        goals=(),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.failure_kind is VerificationFailureKind.OBJECT_MAPPED_ELSEWHERE


def test_picking_up_by_identifier_where_the_plan_put_the_object_verifies(
    household: HouseholdScenario,
) -> None:
    """
    The robot knows where it placed an object, so it may pick it up there again by its
    identifier although the map shows it elsewhere.
    """
    plan_text = "\n".join(
        [
            NavigateToLocationStep(location_name="kitchen_table_1").render_call(),
            PickUpStep(object_name="mug_1").render_call(),
            NavigateToLocationStep(location_name="shelf_1").render_call(),
            PlaceStep(object_name="mug_1", location_name="shelf_1").render_call(),
            PickUpStep(object_name="mug_1").render_call(),
        ]
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        goals=(),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.is_verified


# %% helpers
def extract_literal_assignments(
    *, file_path: Path, names: frozenset[str]
) -> dict[str, Any]:
    """
    :param file_path: Python module source file to parse without importing runtime
        dependencies.
    :param names: Top-level or attribute assignment names to evaluate as literals.
    :return: Evaluated literal values keyed by assignment name.
    """
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    values: dict[str, Any] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        name = (
            target.id
            if isinstance(target, ast.Name)
            else (target.attr if isinstance(target, ast.Attribute) else None)
        )
        if name in names:
            values[name] = ast.literal_eval(node.value)
    return values


# %% plans that verify
def test_open_find_pick_up_close_place_and_chained_give_verify(
    household: HouseholdScenario,
) -> None:
    """
    Opening a closed container, finding a hidden object, closing the container while
    holding the object, placing it, and giving it across chained commands all verify.
    """
    plan_text = "\n".join(
        (
            'navigate(location="fridge_1")',
            'open(location="fridge_1")',
            'find(object="yellow apple")',
            'pick_up(object="yellow apple")',
            'close(location="fridge_1")',
            'navigate(location="kitchen_table_1")',
            'place(object="yellow apple", location="kitchen_table_1")',
            "",
            'navigate(location="kitchen_table_1")',
            'pick_up(object="yellow apple")',
            'navigate(person="operator")',
            'give(object="yellow apple", person="operator")',
        )
    )
    goals = (
        GoalSpecification(
            action=PlaceStep,
            accepted_arguments={
                PlanKeyword.OBJECT: frozenset({"apple_2"}),
                PlanKeyword.LOCATION: frozenset({"kitchen_table_1"}),
            },
        ),
        GoalSpecification(
            action=GiveStep,
            accepted_arguments={
                PlanKeyword.OBJECT: frozenset({"apple_2"}),
                PlanKeyword.PERSON: frozenset({PersonName.OPERATOR}),
            },
        ),
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        goals=goals,
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.is_verified


def test_open_goal_allows_keeping_target_container_open(
    household: HouseholdScenario,
) -> None:
    """
    A plan whose goal is to open a container satisfies verification without reclosing
    it.
    """
    result = PlanVerifier().verify_plan(
        plan_text='navigate(location="fridge_1")\nopen(location="fridge_1")',
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        goals=(
            GoalSpecification(
                action=OpenStep,
                accepted_arguments={PlanKeyword.LOCATION: frozenset({"fridge_1"})},
            ),
        ),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.is_verified


def test_find_with_category_color_and_superlative_verifies(
    household: HouseholdScenario,
) -> None:
    """
    Object search matches CRAM ontology categories, colors, and superlatives.
    """
    plan_text = "\n".join(
        (
            'navigate(location="kitchen_table_1")',
            'find(object="fruit", superlative="biggest")',
            'find(object="red apple")',
            'pick_up(object="red apple")',
            'navigate(person="operator")',
            'give(object="red apple", person="operator")',
        )
    )
    goals = (
        GoalSpecification(
            action=FindObjectStep,
            accepted_arguments={
                PlanKeyword.OBJECT: frozenset({"apple_1"}),
                PlanKeyword.SUPERLATIVE: frozenset({ObjectSuperlative.BIGGEST}),
            },
        ),
        GoalSpecification(
            action=GiveStep,
            accepted_arguments={
                PlanKeyword.OBJECT: frozenset({"apple_1"}),
                PlanKeyword.PERSON: frozenset({PersonName.OPERATOR}),
            },
        ),
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        goals=goals,
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.is_verified


def test_count_find_out_and_say_result_verify_across_commands(
    household: HouseholdScenario,
) -> None:
    """
    Counting by category and inspecting a discovered person feature produce results that
    subsequent say steps speak cleanly.
    """
    plan_text = "\n".join(
        (
            'navigate(location="kitchen_1")',
            'count(object="drinking containers")',
            'navigate(person="operator")',
            'say(text="<result>")',
            "",
            'navigate(location="living_room_1")',
            'find(person="person raising their left arm")',
            'find_out(person="person raising their left arm", feature="pose")',
            'navigate(person="operator")',
            'say(text="<result>")',
        )
    )
    goals = (
        GoalSpecification(
            action=CountObjectsStep,
            accepted_arguments={PlanKeyword.OBJECT: frozenset({"drinking containers"})},
        ),
        GoalSpecification(
            action=FindOutStep,
            accepted_arguments={
                PlanKeyword.PERSON: frozenset({"alice"}),
                PlanKeyword.FEATURE: frozenset({PersonFeature.POSE}),
            },
        ),
        GoalSpecification(
            action=SayStep,
            accepted_arguments={PlanKeyword.TEXT: frozenset({SayToken.RESULT})},
        ),
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        goals=goals,
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.is_verified


def test_count_people_follow_guide_and_speech_verify(
    household: HouseholdScenario,
) -> None:
    """
    Counting people, following an unmapped person by descriptor to a destination, and
    guiding with speech all verify cleanly.
    """
    plan_text = "\n".join(
        (
            'navigate(location="living_room_1")',
            'count(person="waving persons")',
            'say(text="<result>")',
            'find(person="waving person")',
            'navigate(person="waving person")',
            'guide(person="waving person", destination="office_1")',
            'say(text="<greeting>")',
            "",
            'navigate(location="bedroom_1")',
            'find(person="lying person pointing to the left")',
            'follow(person="lying person pointing to the left", destination="kitchen_1")',
            'say(text="We arrived in the kitchen.")',
        )
    )
    goals = (
        GoalSpecification(
            action=CountPeopleStep,
            accepted_arguments={PlanKeyword.PERSON: frozenset({"waving persons"})},
        ),
        GoalSpecification(
            action=GuideStep,
            accepted_arguments={
                PlanKeyword.PERSON: frozenset({"charlie"}),
                PlanKeyword.DESTINATION: frozenset({"office_1"}),
            },
        ),
        GoalSpecification(
            action=FollowStep,
            accepted_arguments={
                PlanKeyword.PERSON: frozenset({"bob"}),
                PlanKeyword.DESTINATION: frozenset({"kitchen_1"}),
            },
        ),
        GoalSpecification(
            action=SayStep,
            accepted_arguments={PlanKeyword.TEXT: frozenset({SayToken.GREETING})},
        ),
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        goals=goals,
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.is_verified


def test_sequential_find_person_overwrites_earlier_binding(
    household: HouseholdScenario,
) -> None:
    """
    Finding a generic person in a second command overwrites an earlier binding rather
    than keeping the first person's name.
    """
    plan_text = "\n".join(
        (
            'navigate(location="living_room_1")',
            'find(person="person")',
            'say(text="<greeting>")',
            "",
            'navigate(location="bedroom_1")',
            'find(person="person")',
            'follow(person="person")',
        )
    )
    goals = (
        GoalSpecification(
            action=FollowStep,
            accepted_arguments={PlanKeyword.PERSON: frozenset({"bob"})},
        ),
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        goals=goals,
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.is_verified


def test_blue_shirt_does_not_match_blue_t_shirt(household: HouseholdScenario) -> None:
    """
    Searching for ``blue shirt`` never matches a person wearing a ``blue t shirt``.
    """
    mismatch = PlanVerifier().verify_plan(
        plan_text='navigate(location="living_room_1")\nfind(person="blue shirt")',
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        goals=(),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )
    match = PlanVerifier().verify_plan(
        plan_text='navigate(location="living_room_1")\nfind(person="blue t-shirt")',
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        goals=(
            GoalSpecification(
                action=FindPersonStep,
                accepted_arguments={PlanKeyword.PERSON: frozenset({"alice"})},
            ),
        ),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert mismatch.failure_kind is VerificationFailureKind.PERSON_NOT_FOUND
    assert match.is_verified


def test_moving_an_object_verifies_on_a_house_and_the_kitchen(
    house_scenes: list[GeneralPurposeServiceRobotScene],
    kitchen_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    Moving an object and counting verifies identically across a fixture ProcTHOR map and
    ``KitchenEnvironment``.
    """
    for raw_scene in (house_scenes[0], kitchen_scene):
        context = SituationPerturber().build_episode_context(
            scene=raw_scene,
            situation=SituationKind.CLEAN_MAP,
            random_number_generator=Random(0),
        )
        chosen = context.visible_objects[0]
        target_surface = next(
            place.identifier
            for place in context.scene.furniture
            if place.identifier in context.scene.supporting_surface_place_identifiers
            and place.identifier not in context.scene.openable_place_identifiers
        )
        plan_text = "\n".join(
            (
                f'navigate(location="{chosen.place_identifier}")',
                f'find(object="{chosen.label}")',
                f'pick_up(object="{chosen.label}")',
                f'navigate(location="{target_surface}")',
                f'place(object="{chosen.label}", location="{target_surface}")',
                f'count(object="{chosen.label}")',
                'say(text="<result>")',
            )
        )
        goals = (
            GoalSpecification(
                action=PlaceStep,
                accepted_arguments={
                    PlanKeyword.OBJECT: frozenset({chosen.identifier}),
                    PlanKeyword.LOCATION: frozenset({target_surface}),
                },
            ),
        )

        result = PlanVerifier().verify_plan(
            plan_text=plan_text,
            scene=context.scene,
            truth_state=context.truth_state,
            map_state=context.map_state,
            goals=goals,
            revealed_entity_identifiers=context.revealed_entity_identifiers,
        )

        assert result.is_verified


# %% plans that break a precondition
@pytest.mark.parametrize(
    ("plan_text", "expected_failure"),
    [
        (
            'navigate(location="kitchen_table_1")\nopen(location="kitchen_table_1")',
            VerificationFailureKind.NOT_OPENABLE,
        ),
        (
            'navigate(location="kitchen_table_1")\nclose(location="kitchen_table_1")',
            VerificationFailureKind.NOT_OPENABLE,
        ),
        (
            'navigate(location="kitchen_table_1")\npick_up(object="mug_1")\nnavigate(location="fridge_1")\nopen(location="fridge_1")',
            VerificationFailureKind.HAND_NOT_EMPTY,
        ),
        (
            'navigate(location="fridge_1")\nopen(location="fridge_1")\nopen(location="fridge_1")',
            VerificationFailureKind.CONTAINER_ALREADY_OPEN,
        ),
        (
            'navigate(location="fridge_1")\nclose(location="fridge_1")',
            VerificationFailureKind.CONTAINER_CLOSED,
        ),
        (
            'navigate(location="fridge_1")\nfind(object="apple")',
            VerificationFailureKind.CONTAINER_CLOSED,
        ),
        (
            'navigate(location="fridge_1")\nopen(location="fridge_1")\nfind(object="apple")',
            VerificationFailureKind.CONTAINER_LEFT_OPEN,
        ),
        (
            'navigate(location="kitchen_table_1")\nplace(object="mug_1", location="kitchen_table_1")',
            VerificationFailureKind.NOT_HOLDING_OBJECT,
        ),
        (
            'open(location="fridge_1")',
            VerificationFailureKind.WRONG_LOCATION,
        ),
        (
            'navigate(location="kitchen_table_1")\npick_up(object="mug_1")\nplace(object="mug_1", location="fridge_1")',
            VerificationFailureKind.WRONG_LOCATION,
        ),
        (
            'navigate(location="kitchen_1")\nfind_out(person="alice", feature="pose")',
            VerificationFailureKind.WRONG_LOCATION,
        ),
        (
            'navigate(location="kitchen_1")\nfollow(person="alice", destination="kitchen_1")',
            VerificationFailureKind.WRONG_LOCATION,
        ),
        (
            'navigate(location="kitchen_1")\nguide(person="alice", destination="kitchen_1")',
            VerificationFailureKind.WRONG_LOCATION,
        ),
        (
            'navigate(location="kitchen_table_1")\nfind(object="cup")',
            VerificationFailureKind.OBJECT_NOT_FOUND,
        ),
        (
            'navigate(location="living_room_1")\nfind(person="pointing right")',
            VerificationFailureKind.PERSON_NOT_FOUND,
        ),
        (
            'navigate(person="operator")\nfind_out(person="operator", feature="gesture")',
            VerificationFailureKind.PERSON_NOT_FOUND,
        ),
        (
            'say(text="<result>")',
            VerificationFailureKind.MISSING_RESULT,
        ),
        (
            'navigate(location="kitchen_1")\ncount(object="mug")\nsay(text="<result>")\nsay(text="<result>")',
            VerificationFailureKind.MISSING_RESULT,
        ),
        (
            'say(text="   ")',
            VerificationFailureKind.EMPTY_SPEECH,
        ),
        (
            'navigate(location="kitchen_table_1")\npick_up(object="apple")',
            VerificationFailureKind.OBJECT_NOT_DISCOVERED,
        ),
        (
            'navigate(person="waving person")',
            VerificationFailureKind.PERSON_NOT_DISCOVERED,
        ),
        (
            'navigate(location="sofa_1")\nfind_out(person="waving person", feature="name")',
            VerificationFailureKind.PERSON_NOT_DISCOVERED,
        ),
        (
            'navigate(location="sofa_1")\nfollow(person="waving person")',
            VerificationFailureKind.PERSON_NOT_DISCOVERED,
        ),
        (
            'navigate(location="sofa_1")\nguide(person="waving person", destination="kitchen_1")',
            VerificationFailureKind.PERSON_NOT_DISCOVERED,
        ),
        (
            'navigate(location="fridge_1")\nopen(location="fridge_1")\nfind(object="apple_2")\nclose(location="fridge_1")',
            VerificationFailureKind.UNREVEALED_ENTITY,
        ),
        (
            'navigate(location="fridge_1")\nopen(location="fridge_1")\npick_up(object="apple_2")\nclose(location="fridge_1")',
            VerificationFailureKind.UNREVEALED_ENTITY,
        ),
        (
            'navigate(location="fridge_1")\nopen(location="fridge_1")\nfind(object="yellow apple")\npick_up(object="apple_2")\nclose(location="fridge_1")',
            VerificationFailureKind.UNREVEALED_ENTITY,
        ),
        (
            'navigate(location="bedroom_1")\nfind(person="bob")',
            VerificationFailureKind.UNREVEALED_ENTITY,
        ),
        (
            'navigate(person="operator")\nguide(person="operator", destination="secret_room_1")',
            VerificationFailureKind.UNREVEALED_ENTITY,
        ),
    ],
)
def test_a_broken_precondition_fails_with_its_kind(
    plan_text: str,
    expected_failure: VerificationFailureKind,
    household: HouseholdScenario,
) -> None:
    """
    Precondition, discovery, and anti-clairvoyance violations report the exact
    :class:`VerificationFailureKind`.
    """
    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        goals=(),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.failure_kind is expected_failure


@pytest.mark.parametrize(
    "plan_text",
    [
        'navigate(location="kitchen_table_1")\nplace(object="apple", location="kitchen_table_1")',
        'navigate(person="operator")\ngive(object="apple", person="operator")',
    ],
)
def test_spoken_phrase_place_and_give_without_prior_find_fail(
    plan_text: str, household: HouseholdScenario
) -> None:
    """
    Spoken object phrases on ``place`` and ``give`` without a preceding ``find`` fail
    with :attr:`VerificationFailureKind.OBJECT_NOT_DISCOVERED` even while holding an
    object.
    """
    holding_state = GeneralPurposeServiceRobotState(
        robot_location=household.truth_state.robot_location,
        held_object="apple_1",
        object_locations={
            key: value
            for key, value in household.truth_state.object_locations.items()
            if key != "apple_1"
        },
        open_containers=household.truth_state.open_containers,
        object_colors=household.truth_state.object_colors,
        people=household.truth_state.people,
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=holding_state,
        map_state=holding_state,
        goals=(),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.failure_kind is VerificationFailureKind.OBJECT_NOT_DISCOVERED


def test_missing_required_superlative_fails_goal_satisfaction(
    household: HouseholdScenario,
) -> None:
    """
    Finding an object without the required superlative fails goal satisfaction.
    """
    goals = (
        GoalSpecification(
            action=FindObjectStep,
            accepted_arguments={
                PlanKeyword.OBJECT: frozenset({"apple_1"}),
                PlanKeyword.SUPERLATIVE: frozenset({ObjectSuperlative.BIGGEST}),
            },
        ),
    )

    result = PlanVerifier().verify_plan(
        plan_text='navigate(location="kitchen_table_1")\nfind(object="apple")',
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        goals=goals,
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.failure_kind is VerificationFailureKind.GOAL_NOT_SATISFIED


# %% vocabulary parity
def test_robokudo_gpsr_vocabulary_parity() -> None:
    """
    Posture, gesture, clothing, color, and superlative enums stay aligned with
    RoboKudo's GPSR annotators.
    """
    repo_root = Path(__file__).resolve().parents[3]
    sitting_path = repo_root / "robokudo/src/robokudo/annotators/gpsr/sitting.py"
    activity_path = (
        repo_root / "robokudo/src/robokudo/annotators/gpsr/human_activity_annotator.py"
    )
    impl_path = (
        repo_root
        / "robokudo/src/robokudo/descriptors/analysis_engines/gpsr/gpsr_implementation.py"
    )
    if not (sitting_path.exists() and activity_path.exists() and impl_path.exists()):
        pytest.skip("RoboKudo GPSR modules are absent")

    postures = extract_literal_assignments(
        file_path=sitting_path, names=frozenset({"SITTING", "STANDING", "LAYING"})
    )
    activity_none = extract_literal_assignments(
        file_path=activity_path, names=frozenset({"NONE"})
    )
    attributes = extract_literal_assignments(
        file_path=impl_path,
        names=frozenset(
            {
                "waving_raising_attributes",
                "pointing_attributes",
                "clothes_attributes",
                "color_attributes",
                "object_attributes",
            }
        ),
    )

    assert set(PersonPosture) == set(postures.values())
    assert PersonGesture.NONE.value == activity_none["NONE"]
    assert set(PersonGesture) == (
        {PersonGesture.NONE.value}
        | set(attributes["waving_raising_attributes"])
        | set(attributes["pointing_attributes"])
    )
    assert set(ClothingItem) == set(attributes["clothes_attributes"])
    assert set(Color) == set(attributes["color_attributes"])
    assert set(ObjectSuperlative) == set(attributes["object_attributes"])


def test_official_command_generator_vocabulary_parity() -> None:
    """
    Descriptor matching, object superlatives, clothing, and person features accept every
    term from the official RoboCup@Home CommandGenerator when available locally.
    """
    generator_path = (
        Path.home() / "i/CommandGenerator/src/robocupathome_generator/gpsr_commands.py"
    )
    if not generator_path.exists():
        pytest.skip("Official CommandGenerator checkout not found")

    literals = extract_literal_assignments(
        file_path=generator_path,
        names=frozenset(
            {
                "gesture_person_list",
                "gesture_person_plural_list",
                "pose_person_list",
                "pose_person_plural_list",
                "person_info_list",
                "object_comp_list",
                "color_list",
                "clothe_list",
                "clothes_list",
            }
        ),
    )
    sample_people = (
        *(
            PersonState(
                name=f"guest_posture_{posture.name}",
                location="living_room_1",
                posture=posture,
            )
            for posture in PersonPosture
        ),
        *(
            PersonState(
                name=f"guest_gesture_{gesture.name}",
                location="living_room_1",
                gesture=gesture,
            )
            for gesture in PersonGesture
            if gesture is not PersonGesture.NONE
        ),
        *(
            PersonState(
                name=f"guest_clothing_{item.name}",
                location="living_room_1",
                clothing_color=Color.BLUE,
                clothing_item=item,
            )
            for item in ClothingItem
        ),
    )

    for phrase in (
        *literals["gesture_person_list"],
        *literals["gesture_person_plural_list"],
        *literals["pose_person_list"],
        *literals["pose_person_plural_list"],
    ):
        assert any(
            person.matches_descriptor(descriptor=phrase) for person in sample_people
        ), phrase

    for item_phrase in (*literals["clothe_list"], *literals["clothes_list"]):
        assert any(
            person.matches_descriptor(descriptor=f"blue {item_phrase}")
            for person in sample_people
        ), item_phrase

    assert set(Color) == set(literals["color_list"])
    assert set(ObjectSuperlative) == set(literals["object_comp_list"])
    assert set(literals["person_info_list"]) <= set(PersonFeature)


# %% official GPSR commands
@dataclass(frozen=True, kw_only=True)
class GoalExample:
    """
    A goal written as the call that meets it, with the identifiers resolved.
    """

    call: str
    """
    The call whose action and arguments the goal accepts.
    """

    robot_location: str | None = None
    """
    Where the robot must stand when it carries the call out, or none if anywhere.
    """

    person_beside_robot: str | None = None
    """
    Who must stand beside the robot when it carries the call out, or none if nobody.
    """

    def to_goal_specification(self) -> GoalSpecification:
        """
        :return: The goal met by exactly this call.
        """
        step = PlanStep.parse_call(line=self.call)
        return GoalSpecification(
            action=type(step),
            accepted_arguments={
                keyword: frozenset({value})
                for keyword, value in step.keyword_arguments().items()
            },
            robot_location=self.robot_location,
            person_beside_robot=self.person_beside_robot,
        )


@dataclass(frozen=True, kw_only=True)
class WrongPlanExample:
    """
    A plan a careless planner could write for a command, and why it fails.
    """

    plan: list[str]
    """
    The calls of the plan, one per line.
    """

    failure: VerificationFailureKind
    """
    Why the plan fails.
    """


@dataclass(frozen=True, kw_only=True)
class CommandPlanExample:
    """
    A spoken command with the plan that carries it out on the household.
    """

    official_templates: list[str]
    """
    The templates and follow-ups of the official command generator the command uses.
    """

    instruction: str
    """
    What the operator says.
    """

    spoken_names: list[str]
    """
    The names of people the instruction says, which the plan may therefore use.
    """

    plan: list[str]
    """
    The calls of the plan, one per line.
    """

    goals: list[GoalExample]
    """
    What the plan must achieve.
    """

    wrong_plans: list[WrongPlanExample]
    """
    Plans that break the command.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> CommandPlanExample:
        """
        :param data: One entry of :attr:`CommandPlanFile.OFFICIAL_COMMAND_PLANS`.
        :return: The example the entry writes.
        """
        return cls(
            **data
            | {
                "goals": [GoalExample(**goal) for goal in data["goals"]],
                "wrong_plans": [
                    WrongPlanExample(
                        plan=wrong_plan["plan"],
                        failure=VerificationFailureKind(wrong_plan["failure"]),
                    )
                    for wrong_plan in data["wrong_plans"]
                ],
            }
        )

    def verify(
        self, *, plan: list[str], household: HouseholdScenario
    ) -> VerificationFailureKind | None:
        """
        :param plan: A plan for this command.
        :param household: The map the command is spoken in.
        :return: Why the plan fails on the household, or none if it verifies.
        """
        return (
            PlanVerifier()
            .verify_plan(
                plan_text="\n".join(plan),
                scene=household.scene,
                truth_state=household.truth_state,
                map_state=household.map_state,
                goals=tuple(goal.to_goal_specification() for goal in self.goals),
                revealed_entity_identifiers=household.revealed_entity_identifiers
                | frozenset(self.spoken_names),
            )
            .failure_kind
        )


COMMAND_PLAN_EXAMPLES = [
    CommandPlanExample.from_json(data=entry)
    for entry in json.loads(CommandPlanFile.OFFICIAL_COMMAND_PLANS.read_text())
]


@pytest.mark.parametrize(
    "example", COMMAND_PLAN_EXAMPLES, ids=lambda example: example.instruction
)
def test_the_plan_of_an_official_command_verifies(
    example: CommandPlanExample, household: HouseholdScenario
) -> None:
    """
    Every command of the official generator, said as a person says it, has a plan in the
    plan language that verifies in the order the robot must act.
    """
    assert example.verify(plan=example.plan, household=household) is None


@pytest.mark.parametrize(
    ("example", "wrong_plan"),
    [
        (example, wrong_plan)
        for example in COMMAND_PLAN_EXAMPLES
        for wrong_plan in example.wrong_plans
    ],
    ids=lambda value: (
        value.instruction
        if isinstance(value, CommandPlanExample)
        else value.failure.value
    ),
)
def test_a_wrong_plan_of_an_official_command_fails(
    example: CommandPlanExample,
    wrong_plan: WrongPlanExample,
    household: HouseholdScenario,
) -> None:
    """
    A plan that acts in the wrong order, at the wrong place or for the wrong person
    fails with the reason it breaks the command.
    """
    assert example.verify(plan=wrong_plan.plan, household=household) is (
        wrong_plan.failure
    )


def test_the_examples_cover_every_official_command_template() -> None:
    """
    Every template and follow-up of the official command generator is used by an
    example.
    """
    generator_path = (
        Path.home() / "i/CommandGenerator/src/robocupathome_generator/gpsr_commands.py"
    )
    if not generator_path.exists():
        pytest.skip("Official CommandGenerator checkout not found")
    templates = extract_literal_assignments(
        file_path=generator_path,
        names=frozenset({"templates", "followup_templates"}),
    )

    assert {
        template
        for example in COMMAND_PLAN_EXAMPLES
        for template in example.official_templates
    } == set(templates["templates"]) | set(templates["followup_templates"])
