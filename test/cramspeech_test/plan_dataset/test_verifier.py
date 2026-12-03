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
    GiveStep,
    NavigateToLocationStep,
    ObjectSuperlative,
    PersonFeature,
    PersonName,
    PickUpStep,
    PlaceStep,
)
from cramspeech.plan_dataset.scene import (
    GeneralPurposeServiceRobotScene,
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
from cramspeech.plan_dataset.verifier import PlanVerifier, VerificationFailureKind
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
        named_entity_identifiers=(frozenset({give.object_name}),),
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
        named_entity_identifiers=(frozenset({pick_up.object_name}),),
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
        named_entity_identifiers=(frozenset({place_identifier}),),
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
        named_entity_identifiers=(
            frozenset({container_identifier, hidden_identifier}),
        ),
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
        named_entity_identifiers=(frozenset({"shelf_1", "mug_1"}),),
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
        named_entity_identifiers=(frozenset({"kitchen_table_1", "mug_1", "shelf_1"}),),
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
            'find(object="apple")',
            'pick_up(object="apple")',
            'close(location="fridge_1")',
            'navigate(location="kitchen_table_1")',
            'place(object="apple", location="kitchen_table_1")',
            "",
            'navigate(location="kitchen_table_1")',
            'pick_up(object="apple")',
            'navigate(person="operator")',
            'give(object="apple", person="operator")',
        )
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        named_entity_identifiers=(
            frozenset({"fridge_1", "apple_2", "kitchen_table_1"}),
            frozenset({"kitchen_table_1", "apple_2", PersonName.OPERATOR}),
        ),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.is_verified


def test_a_command_may_leave_open_the_container_its_last_step_opens(
    household: HouseholdScenario,
) -> None:
    """
    A plan whose command ends with opening a container verifies without reclosing it.
    """
    result = PlanVerifier().verify_plan(
        plan_text='navigate(location="fridge_1")\nopen(location="fridge_1")',
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        named_entity_identifiers=(frozenset({"fridge_1"}),),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.is_verified


def test_find_with_category_and_superlative_verifies(
    household: HouseholdScenario,
) -> None:
    """
    Object search matches CRAM ontology categories and superlatives.
    """
    plan_text = "\n".join(
        (
            'navigate(location="kitchen_table_1")',
            'find(object="fruit", superlative="biggest")',
            'find(object="apple")',
            'pick_up(object="apple")',
            'navigate(person="operator")',
            'give(object="apple", person="operator")',
        )
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        named_entity_identifiers=(
            frozenset({"kitchen_table_1", "apple_1", PersonName.OPERATOR}),
        ),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.is_verified


def test_count_find_out_and_say_result_verify_across_commands(
    household: HouseholdScenario,
) -> None:
    """
    Counting by category and inspecting a discovered person feature produce results that
    subsequent say steps speak cleanly.

    The counted words name no entity.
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

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        named_entity_identifiers=(
            frozenset({"kitchen_1", PersonName.OPERATOR}),
            frozenset({"living_room_1", "alice", PersonName.OPERATOR}),
        ),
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
            'navigate(person="operator")',
            'say(text="<result>")',
            'navigate(location="living_room_1")',
            'find(person="waving person")',
            'navigate(person="waving person")',
            'guide(person="waving person", destination="office_1")',
            'say(text="<greeting>")',
            "",
            'navigate(location="bedroom_1")',
            'find(person="lying person")',
            'follow(person="lying person", destination="kitchen_1")',
            'say(text="We arrived in the kitchen.")',
        )
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        named_entity_identifiers=(
            frozenset({"living_room_1", "charlie", "office_1", PersonName.OPERATOR}),
            frozenset({"bedroom_1", "bob", "kitchen_1"}),
        ),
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

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        named_entity_identifiers=(
            frozenset({"living_room_1", "alice"}),
            frozenset({"bedroom_1", "bob"}),
        ),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.is_verified


def test_blue_shirt_does_not_match_blue_t_shirt(household: HouseholdScenario) -> None:
    """
    Searching for a person wearing a blue shirt never finds a person wearing a blue t
    shirt.
    """
    mismatch = PlanVerifier().verify_plan(
        plan_text='navigate(location="living_room_1")\n'
        'find(person="person wearing a blue shirt")',
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        named_entity_identifiers=(frozenset({"living_room_1"}),),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )
    match = PlanVerifier().verify_plan(
        plan_text='navigate(location="living_room_1")\n'
        'find(person="person wearing a blue t shirt")',
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        named_entity_identifiers=(frozenset({"living_room_1", "alice"}),),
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
                'navigate(person="operator")',
                'say(text="<result>")',
            )
        )

        result = PlanVerifier().verify_plan(
            plan_text=plan_text,
            scene=context.scene,
            truth_state=context.truth_state,
            map_state=context.map_state,
            named_entity_identifiers=(
                frozenset(
                    {
                        chosen.place_identifier,
                        chosen.identifier,
                        target_surface,
                        PersonName.OPERATOR,
                    }
                ),
            ),
            revealed_entity_identifiers=context.revealed_entity_identifiers,
        )

        assert result.is_verified


# %% plans that act on what the command does not name
@pytest.mark.parametrize(
    ("plan_text", "named_identifiers"),
    [
        ('navigate(location="kitchen_table_1")', {"kitchen_1"}),
        (
            'navigate(location="kitchen_table_1")\npick_up(object="mug_1")',
            {"kitchen_table_1", "apple_1"},
        ),
        (
            'navigate(location="living_room_1")\nfind(person="alice")',
            {"living_room_1"},
        ),
        (
            'navigate(person="operator")\nguide(person="operator", destination="office_1")',
            set(),
        ),
    ],
    ids=["location", "object", "person", "destination"],
)
def test_acting_on_an_entity_the_command_does_not_name_fails(
    plan_text: str, named_identifiers: set[str], household: HouseholdScenario
) -> None:
    """
    A step whose resolved location, object, person or destination is no identifier its
    command names fails, although every identifier is revealed and every precondition
    holds.
    """
    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        named_entity_identifiers=(frozenset(named_identifiers),),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.failure_kind is VerificationFailureKind.UNNAMED_ENTITY


@pytest.mark.parametrize(
    ("plan_text", "named_identifiers"),
    [
        ('navigate(location="kitchen_table_1")\nfind(object="apple")', {"apple_1"}),
        (
            'navigate(location="living_room_1")\nfind(person="person")',
            {"alice"},
        ),
        (
            'navigate(location="kitchen_table_1")\ncount(object="fruits")',
            {"kitchen_1"},
        ),
        (
            'navigate(location="living_room_1")\ncount(person="people")',
            {"alice"},
        ),
        (
            'navigate(location="kitchen_1")\nfind(object="apple")\nfind(object="mug")',
            {"kitchen_1", "apple_1", "mug_1"},
        ),
    ],
    ids=[
        "find object",
        "find person",
        "count objects",
        "count people",
        "find where an earlier find left the robot",
    ],
)
def test_looking_where_the_command_names_no_location_fails(
    plan_text: str, named_identifiers: set[str], household: HouseholdScenario
) -> None:
    """
    A find or count step fails while the robot stands at a location its command does not
    name, as when an earlier find has taken the robot to another place.
    """
    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        named_entity_identifiers=(frozenset(named_identifiers),),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.failure_kind is VerificationFailureKind.UNNAMED_ENTITY


def test_each_command_may_act_only_on_what_it_names(
    household: HouseholdScenario,
) -> None:
    """
    An entity the first command names is no entity the second command may act on.
    """
    result = PlanVerifier().verify_plan(
        plan_text='navigate(location="kitchen_1")\n\nnavigate(location="kitchen_1")',
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        named_entity_identifiers=(frozenset({"kitchen_1"}), frozenset()),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.failure_kind is VerificationFailureKind.UNNAMED_ENTITY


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
            'navigate(person="operator")\nsay(text="<result>")',
            VerificationFailureKind.MISSING_RESULT,
        ),
        (
            'navigate(location="kitchen_1")\ncount(object="mug")\nnavigate(person="operator")\nsay(text="<result>")\nsay(text="<result>")',
            VerificationFailureKind.MISSING_RESULT,
        ),
        (
            'say(text="<greeting>")',
            VerificationFailureKind.NO_LISTENER,
        ),
        (
            'navigate(person="operator")\nnavigate(location="kitchen_table_1")\nsay(text="hello")',
            VerificationFailureKind.NO_LISTENER,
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
            'navigate(location="fridge_1")\nopen(location="fridge_1")\nfind(object="apple")\npick_up(object="apple_2")\nclose(location="fridge_1")',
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
    Precondition, discovery, and anti-clairvoyance violations of a command that names
    every entity of the household report the exact :class:`VerificationFailureKind`.
    """
    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        named_entity_identifiers=(household.entity_identifiers,),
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
        people=household.truth_state.people,
    )

    result = PlanVerifier().verify_plan(
        plan_text=plan_text,
        scene=household.scene,
        truth_state=holding_state,
        map_state=holding_state,
        named_entity_identifiers=(household.entity_identifiers,),
        revealed_entity_identifiers=household.revealed_entity_identifiers,
    )

    assert result.failure_kind is VerificationFailureKind.OBJECT_NOT_DISCOVERED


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
    Descriptor matching, object superlatives, clothing, and person features use every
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

    for item, singular_item, plural_item in zip(
        ClothingItem, literals["clothe_list"], literals["clothes_list"]
    ):
        description = PersonState.describe_clothing(color=Color.BLUE, item=item)
        assert description.singular.endswith(f" blue {singular_item}")
        assert description.plural == f"people wearing blue {plural_item}"

    assert set(Color) == set(literals["color_list"])
    assert set(ObjectSuperlative) == set(literals["object_comp_list"])
    assert set(literals["person_info_list"]) <= set(PersonFeature)


# %% official GPSR commands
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

    named: list[str]
    """
    The identifiers of the rooms, places, objects and people the instruction names,
    which the plan may therefore act on.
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
                named_entity_identifiers=(frozenset(self.named),),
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
