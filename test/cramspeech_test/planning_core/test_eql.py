"""
Asking a world graph what is where with queries of the entity query language.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from cramspeech.planning_core.eql import AnswerKey, EqlQuery, WorldQueryEngine
from cramspeech.planning_core.world import HouseholdItemNode, WorldGraph
from typing_extensions import Any


# %% expected answers
def describe_room(
    *, name: str, places: list[dict[AnswerKey, Any]]
) -> dict[AnswerKey, Any]:
    """
    :param name: The identifier of a room.
    :param places: The places the answer names in it.
    :return: The room as an answer describes it.
    """
    return {AnswerKey.NAME: name, AnswerKey.PLACES: places}


def describe_place(
    *, name: str, is_open: bool | None = None, items: list[str] | None = None
) -> dict[AnswerKey, Any]:
    """
    :param name: The identifier of a place.
    :param is_open: Whether it stands open, or none for a place that does not open.
    :param items: The items the answer names at it, or none if it names none.
    :return: The place as an answer describes it.
    """
    description: dict[AnswerKey, Any] = {AnswerKey.NAME: name}
    if is_open is not None:
        description[AnswerKey.OPEN] = is_open
    if items is not None:
        description[AnswerKey.ITEMS] = items
    return description


# %% answers
@pytest.mark.parametrize(
    ("eql", "expected_answer"),
    [
        (
            "an(entity(room))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[
                            describe_place(name="side_table_1"),
                            describe_place(name="fridge_1", is_open=False),
                        ],
                    ),
                    describe_room(
                        name="bedroom_1", places=[describe_place(name="desk_1")]
                    ),
                ]
            },
        ),
        (
            "an(entity(room).where(contains(room.names, 'Kitchen')))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[
                            describe_place(name="side_table_1"),
                            describe_place(name="fridge_1", is_open=False),
                        ],
                    )
                ]
            },
        ),
        (
            "an(entity(place).where(contains(place.names, 'fridge_1')))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[
                            describe_place(
                                name="fridge_1", is_open=False, items=["bowl_1"]
                            )
                        ],
                    )
                ]
            },
        ),
        (
            "an(entity(place).where(contains(place.names, 'side table')))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[
                            describe_place(
                                name="side_table_1", items=["apple_1", "knife_1"]
                            )
                        ],
                    )
                ]
            },
        ),
        (
            "an(entity(place).where(contains(place.names, 'table')))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[
                            describe_place(
                                name="side_table_1", items=["apple_1", "knife_1"]
                            )
                        ],
                    ),
                    describe_room(
                        name="bedroom_1",
                        places=[describe_place(name="desk_1", items=["orange_1"])],
                    ),
                ]
            },
        ),
        (
            "an(entity(place).where(contains(place.names, 'table'), "
            "contains(place.room.names, 'bedroom')))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="bedroom_1",
                        places=[describe_place(name="desk_1", items=["orange_1"])],
                    )
                ]
            },
        ),
        (
            "an(entity(place).where(contains(place.capabilities, 'openable')))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[
                            describe_place(
                                name="fridge_1", is_open=False, items=["bowl_1"]
                            )
                        ],
                    )
                ]
            },
        ),
        (
            "an(entity(place).where(contains(place.names, 'fridge'), "
            "place.is_open == False))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[
                            describe_place(
                                name="fridge_1", is_open=False, items=["bowl_1"]
                            )
                        ],
                    )
                ]
            },
        ),
        (
            "an(entity(place).where(contains(place.names, 'fridge'), "
            "place.is_open != False))",
            {AnswerKey.ROOMS: []},
        ),
        (
            "an(entity(place).where(or_(contains(place.names, 'desk'), "
            "contains(place.names, 'fridge'))))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="bedroom_1",
                        places=[describe_place(name="desk_1", items=["orange_1"])],
                    ),
                    describe_room(
                        name="kitchen_1",
                        places=[
                            describe_place(
                                name="fridge_1", is_open=False, items=["bowl_1"]
                            )
                        ],
                    ),
                ]
            },
        ),
        (
            "an(entity(place).where(contains(place.room.names, 'kitchen'), "
            "not_(contains(place.names, 'table'))))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[
                            describe_place(
                                name="fridge_1", is_open=False, items=["bowl_1"]
                            )
                        ],
                    )
                ]
            },
        ),
        (
            "an(entity(place).where(and_(contains(place.names, 'table'), "
            "contains(place.room.names, 'kitchen'))))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[
                            describe_place(
                                name="side_table_1", items=["apple_1", "knife_1"]
                            )
                        ],
                    )
                ]
            },
        ),
        (
            "an(entity(item).where(contains(item.names, 'apple')))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[describe_place(name="side_table_1", items=["apple_1"])],
                    )
                ]
            },
        ),
        (
            "an(entity(item).where(contains(item.names, 'fruit')))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[describe_place(name="side_table_1", items=["apple_1"])],
                    ),
                    describe_room(
                        name="bedroom_1",
                        places=[describe_place(name="desk_1", items=["orange_1"])],
                    ),
                ]
            },
        ),
        (
            "an(entity(item).where(contains(item.names, 'fruit'), "
            "contains(item.room.names, 'kitchen')))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[describe_place(name="side_table_1", items=["apple_1"])],
                    )
                ]
            },
        ),
        (
            "an(entity(item).where(contains(item.place.capabilities, 'openable')))",
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[
                            describe_place(
                                name="fridge_1", is_open=False, items=["bowl_1"]
                            )
                        ],
                    )
                ]
            },
        ),
        (
            "an(entity(item).where(contains(item.names, 'tomato')))",
            {AnswerKey.ROOMS: []},
        ),
    ],
)
def test_query_answers_with_the_matching_rooms_places_and_items(
    world_graph: WorldGraph, eql: str, expected_answer: dict[AnswerKey, Any]
) -> None:
    """
    Rooms, places and items are found by their identifier, their type and their more
    general types, whatever the case of the word.

    An item inside the closed fridge is in no answer.
    """
    result = WorldQueryEngine(world_graph=world_graph).answer_query(
        query=EqlQuery(eql=eql)
    )

    assert json.loads(result.text) == expected_answer


def test_answer_is_one_line_of_json_and_names_a_room_without_places_alone(
    world_graph: WorldGraph,
) -> None:
    """
    The answer is short, since every token of it counts for the model.
    """
    result = WorldQueryEngine(
        world_graph=replace(world_graph, places=(), objects=())
    ).answer_query(query=EqlQuery.from_room_word(word="kitchen"))

    assert "\n" not in result.text
    assert json.loads(result.text) == {AnswerKey.ROOMS: [{AnswerKey.NAME: "kitchen_1"}]}


def test_open_container_shows_what_is_inside(world_graph: WorldGraph) -> None:
    """
    The tomato inside the fridge is visible once the fridge is open.
    """
    query = EqlQuery.from_place_words(place_word="fridge")

    closed = WorldQueryEngine(world_graph=world_graph).answer_query(query=query)
    opened = WorldQueryEngine(
        world_graph=world_graph, open_containers=frozenset({"fridge_1"})
    ).answer_query(query=query)

    assert json.loads(closed.text) == {
        AnswerKey.ROOMS: [
            describe_room(
                name="kitchen_1",
                places=[
                    describe_place(name="fridge_1", is_open=False, items=["bowl_1"])
                ],
            )
        ]
    }
    assert json.loads(opened.text) == {
        AnswerKey.ROOMS: [
            describe_room(
                name="kitchen_1",
                places=[
                    describe_place(
                        name="fridge_1", is_open=True, items=["bowl_1", "tomato_1"]
                    )
                ],
            )
        ]
    }


@pytest.mark.parametrize(
    ("query", "expected_answer"),
    [
        (
            EqlQuery.from_object_word(word="apple"),
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="kitchen_1",
                        places=[describe_place(name="side_table_1", items=["apple_1"])],
                    )
                ],
                AnswerKey.HOLDING: ["cup_1"],
            },
        ),
        (
            EqlQuery.from_object_word(word="cup"),
            {AnswerKey.ROOMS: [], AnswerKey.HOLDING: ["cup_1"]},
        ),
        (
            EqlQuery.from_room_word(word="bedroom"),
            {
                AnswerKey.ROOMS: [
                    describe_room(
                        name="bedroom_1", places=[describe_place(name="desk_1")]
                    )
                ]
            },
        ),
    ],
)
def test_only_an_answer_about_objects_says_what_the_robot_holds(
    world_graph: WorldGraph, query: EqlQuery, expected_answer: dict[AnswerKey, Any]
) -> None:
    """
    The held cup is at no place, so it never is a match, but every answer about objects
    names it, also one without a match.
    """
    cup = HouseholdItemNode(identifier="cup_1", label="cup")
    engine = WorldQueryEngine(world_graph=replace(world_graph, held_objects=(cup,)))

    result = engine.execute_query(query=query)

    assert json.loads(result.text) == expected_answer
    assert ("cup_1" in engine.revealed_object_identifiers) == (
        AnswerKey.HOLDING in expected_answer
    )


# %% what an answer reveals
def test_answer_stops_at_the_maximum_and_reveals_only_what_it_names(
    world_graph: WorldGraph,
) -> None:
    """
    The answer says how many matches are missing, and only the shown ones are revealed.
    """
    engine = WorldQueryEngine(world_graph=world_graph, maximum_returned_matches=1)

    result = engine.execute_query(query=EqlQuery.from_place_words(place_word="table"))

    assert json.loads(result.text) == {
        AnswerKey.ROOMS: [
            describe_room(
                name="kitchen_1",
                places=[
                    describe_place(name="side_table_1", items=["apple_1", "knife_1"])
                ],
            )
        ],
        AnswerKey.MORE_MATCHES: 1,
    }
    assert engine.revealed_location_identifiers == {"kitchen_1", "side_table_1"}
    assert engine.revealed_object_identifiers == {"apple_1", "knife_1"}


@pytest.mark.parametrize(
    "eql",
    [
        "__import__('os')",
        "an(entity(room)",
        "an(entity(place).where(contains(item.names, 'apple')))",
        "an(entity(item).where(contains(item.label, 'apple')))",
        "an(entity(place).where(contains(place.capabilities, 'edible')))",
    ],
)
def test_bad_query_gets_the_error_text_and_reveals_nothing(
    world_graph: WorldGraph, eql: str
) -> None:
    """
    A query that is no query of the tool, such as one that asks a place for an item
    condition, an unknown attribute or an unknown capability, gets the error text.
    """
    engine = WorldQueryEngine(world_graph=world_graph)

    result = engine.execute_query(query=EqlQuery(eql=eql))

    assert result.text == WorldQueryEngine.error_text
    assert not engine.revealed_location_identifiers
    assert not engine.revealed_object_identifiers
