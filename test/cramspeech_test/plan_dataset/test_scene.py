"""
Reading the rooms, furniture and objects of a map into a scene.
"""

from __future__ import annotations

from cramspeech.plan_dataset.scene import (
    EntityNamer,
    GeneralPurposeServiceRobotScene,
    RoomKind,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Door,
    Drawer,
    Floor,
    Handle,
    KitchenIsland,
    Oven,
    Shelf,
)


# %% helpers
def label_of(*, annotation_class: type) -> str:
    """
    :return: The words a scene uses for the class.
    """
    return EntityNamer().name_entity(type_name=annotation_class.__name__).label


# %% kitchen environment
def test_kitchen_environment_names_its_bedroom_like_a_bedroom(
    kitchen_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    The kitchen environment annotates its bedroom as ``bed_room``, which the scene reads
    as the bedroom kind.
    """
    assert RoomKind.BEDROOM in {room.kind for room in kitchen_scene.rooms}


def test_kitchen_environment_furniture_holds_the_oven_and_the_island(
    kitchen_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    An oven and a kitchen island are furniture although they have no supporting surface
    or storage space of their own.
    """
    labels = {place.label for place in kitchen_scene.furniture}
    assert {
        label_of(annotation_class=Oven),
        label_of(annotation_class=KitchenIsland),
    } <= labels


def test_kitchen_environment_furniture_leaves_out_its_parts(
    kitchen_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    Floors, drawers, doors and handles are neither furniture nor objects.
    """
    part_labels = {
        label_of(annotation_class=annotation_class)
        for annotation_class in (Floor, Drawer, Door, Handle)
    }
    labels = {place.label for place in kitchen_scene.furniture} | {
        scene_object.label for scene_object in kitchen_scene.objects
    }
    assert not labels & part_labels


def test_every_piece_of_kitchen_furniture_stands_in_a_room(
    kitchen_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    The furniture of the kitchen environment is no kinematic descendant of a floor, so
    its room comes from the floor it stands over.
    """
    room_identifiers = {room.identifier for room in kitchen_scene.rooms}
    assert {
        place.room_identifier for place in kitchen_scene.furniture
    } <= room_identifiers


# %% apartment environment
def test_apartment_environment_has_one_default_room(
    apartment_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    The apartment environment annotates no rooms, so the scene names one room for the
    whole map.
    """
    [room] = apartment_scene.rooms
    assert room.kind is RoomKind.APARTMENT
    assert {place.room_identifier for place in apartment_scene.furniture} == {
        room.identifier
    }


def test_a_shelf_does_not_open(
    apartment_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    A shelf is a cabinet with no doors to open, so its contents are never hidden.
    """
    [shelf] = [
        place
        for place in apartment_scene.furniture
        if place.label == label_of(annotation_class=Shelf)
    ]
    assert shelf.identifier not in apartment_scene.openable_place_identifiers
