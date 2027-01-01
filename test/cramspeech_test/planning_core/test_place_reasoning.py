"""
Inferring where an object nobody sees probably is.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from cramspeech.planning_core.eql import WorldQueryEngine
from cramspeech.planning_core.household_knowledge import HouseholdKnowledge
from cramspeech.planning_core.place_reasoning import (
    PlaceAssessment,
    PlaceEvidence,
    PlaceReasoner,
)
from cramspeech.planning_core.world import (
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    RoomKind,
    RoomNode,
    WorldGraph,
)


# %% a house with closed furniture in every room
def create_cabinet(*, label: str, room: str) -> PlaceNode:
    """
    :param label: The words for the type of the furniture.
    :param room: The room it stands in.
    :return: The only furniture of that type, which opens.
    """
    return PlaceNode(
        identifier=f"{label.replace(' ', '_')}_1",
        label=label,
        room_identifier=room,
        capabilities=frozenset({PlaceCapability.OPENABLE}),
    )


@pytest.fixture
def house_with_closed_furniture() -> WorldGraph:
    """
    :return: A bedroom with a wardrobe, a living room with a dresser and a table, and a
        kitchen with a microwave, a cupboard and a fridge. No object is in sight.
    """
    return WorldGraph(
        world_identifier="closed_furniture",
        source_digest="",
        rooms=(
            RoomNode(identifier="bedroom_1", kind=RoomKind.BEDROOM),
            RoomNode(identifier="living_room_1", kind=RoomKind.LIVING_ROOM),
            RoomNode(identifier="kitchen_1", kind=RoomKind.KITCHEN),
        ),
        places=(
            create_cabinet(label="wardrobe", room="bedroom_1"),
            create_cabinet(label="dresser", room="living_room_1"),
            PlaceNode(
                identifier="table_1",
                label="table",
                room_identifier="living_room_1",
                capabilities=frozenset({PlaceCapability.SUPPORTING_SURFACE}),
            ),
            create_cabinet(label="microwave", room="kitchen_1"),
            create_cabinet(label="cupboard", room="kitchen_1"),
            create_cabinet(label="fridge", room="kitchen_1"),
        ),
        objects=(),
    )


def rank_closed_furniture(
    *, world_graph: WorldGraph, word: str
) -> tuple[PlaceAssessment, ...]:
    """
    :param world_graph: A world.
    :param word: A word for an object.
    :return: The closed furniture of the world, the likeliest first.
    """
    return WorldQueryEngine(world_graph=world_graph).rank_unsearched_containers(
        kinds=HouseholdKnowledge.from_resource().find_kinds(word=word)
    )


# %% evidence
@pytest.mark.parametrize(
    ("word", "ranked_places"),
    [
        (
            "milk",
            ["fridge_1", "microwave_1", "cupboard_1", "wardrobe_1", "dresser_1"],
        ),
        (
            "cereal",
            ["cupboard_1", "microwave_1", "fridge_1", "wardrobe_1", "dresser_1"],
        ),
        (
            "cup",
            ["cupboard_1", "wardrobe_1", "dresser_1", "microwave_1", "fridge_1"],
        ),
        (
            "umbrella",
            ["wardrobe_1", "dresser_1", "cupboard_1", "microwave_1", "fridge_1"],
        ),
    ],
)
def test_usual_place_comes_before_usual_room_and_special_furniture_comes_last(
    house_with_closed_furniture: WorldGraph, word: str, ranked_places: list[str]
) -> None:
    """
    Milk is kept in the fridge and cereal in a cupboard although both are food, a cup is
    used in the kitchen, and nothing is known about an umbrella.
    """
    assessments = rank_closed_furniture(
        world_graph=house_with_closed_furniture, word=word
    )

    assert [assessment.place_identifier for assessment in assessments] == ranked_places


def test_object_of_the_same_kind_in_sight_speaks_for_the_furniture_of_its_room(
    house_with_closed_furniture: WorldGraph,
) -> None:
    """
    Nothing is known about where a pen is kept, but one lies in the living room, so
    another one is likelier in the dresser there than in the wardrobe.
    """
    pen = ObjectNode(identifier="pen_1", label="pen", place_identifier="table_1")
    likeliest, *_ = rank_closed_furniture(
        world_graph=replace(house_with_closed_furniture, objects=(pen,)), word="pen"
    )

    assert likeliest == PlaceAssessment(
        place_identifier="dresser_1",
        evidence=frozenset(
            {PlaceEvidence.SUITED_PLACE, PlaceEvidence.SIMILAR_OBJECT_IN_ROOM}
        ),
    )


def test_hidden_object_is_not_evidence(
    house_with_closed_furniture: WorldGraph,
) -> None:
    """
    A pen inside the closed dresser changes nothing, since the robot does not see it.
    """
    pen = ObjectNode(
        identifier="pen_1", label="pen", place_identifier="dresser_1", is_enclosed=True
    )

    assert rank_closed_furniture(
        world_graph=replace(house_with_closed_furniture, objects=(pen,)), word="pen"
    ) == rank_closed_furniture(world_graph=house_with_closed_furniture, word="pen")


@pytest.mark.parametrize(
    ("word", "suited_places"),
    [
        ("milk", {"fridge_1"}),
        ("cereal", {"cupboard_1"}),
        ("cup", {"wardrobe_1", "dresser_1", "cupboard_1"}),
    ],
)
def test_known_usual_place_rules_out_all_other_furniture(
    house_with_closed_furniture: WorldGraph, word: str, suited_places: set[str]
) -> None:
    """
    An object without a usual place suits all furniture but the special one.
    """
    assert {
        assessment.place_identifier
        for assessment in rank_closed_furniture(
            world_graph=house_with_closed_furniture, word=word
        )
        if assessment.is_suited
    } == suited_places


def test_no_places_give_no_assessments() -> None:
    """
    A house without closed furniture leaves nothing to rank.
    """
    assert (
        PlaceReasoner().rank_places(kinds=("milk",), places=(), visible_items=()) == ()
    )
