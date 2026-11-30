"""
Building maps from ProcTHOR houses without geometry.
"""

from __future__ import annotations

import time
from copy import deepcopy

import pytest
from cramspeech.plan_dataset.exceptions import UnknownProcthorType
from cramspeech.plan_dataset.procthor_source import (
    DescribedObjectType,
    MeshlessProcthorWorldSource,
    NonInteractiveProcthorType,
    ProcthorJsonKey,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Room

from ..dataset.dataset_files import HouseFile


# %% loading
def test_houses_load_with_a_room_for_every_room_of_the_file(
    house_sources: list[MeshlessProcthorWorldSource],
) -> None:
    """
    The source reads every line of the file as a house, and its world holds one room
    annotation for each room of the house.
    """
    assert len(house_sources) == len(HouseFile.HANDMADE_HOUSES.read_text().splitlines())
    for source in house_sources:
        world = source.create_world()
        assert len(world.get_semantic_annotations_by_type(Room)) == len(
            source.house[ProcthorJsonKey.ROOMS]
        )


def test_toilets_are_dropped_with_their_children(
    house_sources: list[MeshlessProcthorWorldSource],
) -> None:
    """
    No body of a world stands for a toilet or for an object that stood on it.
    """
    dropped_identifiers = set()
    for source in house_sources:
        for payload in source.house[ProcthorJsonKey.OBJECTS]:
            if payload[ProcthorJsonKey.IDENTIFIER].startswith(
                NonInteractiveProcthorType.TOILET
            ):
                dropped_identifiers.add(payload[ProcthorJsonKey.IDENTIFIER])
                dropped_identifiers.update(
                    child[ProcthorJsonKey.IDENTIFIER]
                    for child in payload[ProcthorJsonKey.CHILDREN]
                )
    assert dropped_identifiers
    for source in house_sources:
        body_names = {body.name.name for body in source.create_world().bodies}
        assert not body_names & dropped_identifiers


def test_object_of_an_unmapped_type_raises(
    house_sources: list[MeshlessProcthorWorldSource],
) -> None:
    """
    A type that is neither mapped nor listed as non-interactive stops the import.
    """
    house = deepcopy(house_sources[0].house)
    first_object = house[ProcthorJsonKey.OBJECTS][0]
    first_object[ProcthorJsonKey.IDENTIFIER] = (
        "Unobtainium|" + first_object[ProcthorJsonKey.IDENTIFIER].split("|", 1)[1]
    )
    source = MeshlessProcthorWorldSource(name="unmapped", house=house)

    with pytest.raises(UnknownProcthorType) as raised:
        source.create_world()

    assert raised.value.type_name == "Unobtainium"


# %% speed
def test_a_house_builds_in_under_fifty_milliseconds(
    house_sources: list[MeshlessProcthorWorldSource],
) -> None:
    """
    Building a house without geometry is quick enough to do for every house of a
    dataset, judged by the fastest of three builds so a busy machine does not fail it.
    """
    durations = []
    for _ in range(3):
        start = time.perf_counter()
        house_sources[0].create_world()
        durations.append(time.perf_counter() - start)

    assert min(durations) < 0.05


# %% floor items
def test_floor_items_sit_on_the_floor_of_their_room(
    house_sources: list[MeshlessProcthorWorldSource], house_scenes: list
) -> None:
    """
    Each top-level object that is not furniture lies on a floor of the scene, and no
    other object does.
    """
    for source, scene in zip(house_sources, house_scenes):
        floor_items = [
            payload
            for payload in source.house[ProcthorJsonKey.OBJECTS]
            if payload[ProcthorJsonKey.IDENTIFIER].split("|")[0]
            in tuple(DescribedObjectType)
            and not (
                payload[ProcthorJsonKey.IDENTIFIER].startswith(DescribedObjectType.BOX)
                and payload.get(ProcthorJsonKey.CHILDREN)
            )
        ]
        floor_identifiers = {floor.identifier for floor in scene.floors}
        objects_on_floors = [
            scene_object
            for scene_object in scene.objects
            if scene_object.place_identifier in floor_identifiers
        ]
        assert len(objects_on_floors) == len(floor_items)
