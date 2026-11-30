"""
Reading the rooms, furniture and objects of a map into a scene.
"""

from __future__ import annotations

from random import Random

from cramspeech.plan_dataset.procthor_source import MeshlessProcthorWorldSource
from cramspeech.plan_dataset.scene import (
    EntityNamer,
    GeneralPurposeServiceRobotScene,
    RoomKind,
    SceneReader,
)
from cramspeech.plan_dataset.state import SituationPerturber
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Apple,
    CoffeeMachine,
    CounterTop,
    Door,
    Drawer,
    Floor,
    Handle,
    KitchenIsland,
    Mug,
    Oven,
    Room,
    RoomWithWallsAndDoors,
    Shelf,
    Sink,
    Toaster,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body


# %% helpers
def label_of(*, annotation_class: type) -> str:
    """
    :return: The words a scene uses for the class.
    """
    return EntityNamer().name_entity(type_name=annotation_class.__name__).label


def label_of_annotation(*, annotation: HasRootBody) -> str:
    """
    :return: The words a scene uses for the type the annotation models.
    """
    return (
        EntityNamer()
        .name_entity(type_name=SceneReader.read_type_name(annotation=annotation))
        .label
    )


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


# %% completeness and uniqueness
def test_countertop_appliances_are_not_dropped(
    house_sources: list[MeshlessProcthorWorldSource],
    house_scenes: list[GeneralPurposeServiceRobotScene],
) -> None:
    """
    Coffee machines and toasters stay in furniture, and no non-room, non-floor world
    annotation is dropped when reading the fixture houses.
    """
    assert label_of(annotation_class=CoffeeMachine) in {
        place.label for place in house_scenes[1].furniture
    }
    for source, scene in zip(house_sources, house_scenes):
        world = source.create_world()
        kept_count = len(scene.furniture) + len(scene.objects)
        world_annotations = [
            annotation
            for annotation in world.get_semantic_annotations_by_type(HasRootBody)
            if not isinstance(annotation, (Floor, Room))
        ]
        assert kept_count == len(world_annotations)

    world = World.create_with_root_body(root_body_name="toaster_world")
    with world.modify_world():
        floor_body = Body(name=PrefixedName("kitchen|floor"))
        toaster_body = Body(name=PrefixedName("toaster"))
        world.add_connection(
            FixedConnection.create_with_dofs(
                world=world, parent=world.root, child=floor_body
            )
        )
        world.add_connection(
            FixedConnection.create_with_dofs(
                world=world, parent=floor_body, child=toaster_body
            )
        )
        floor = Floor(root=floor_body)
        world.add_semantic_annotation(floor)
        world.add_semantic_annotation(
            RoomWithWallsAndDoors(floor=floor, room_type="Kitchen")
        )
        world.add_semantic_annotation(Toaster(root=toaster_body))
    toaster_scene = GeneralPurposeServiceRobotScene.from_world(world=world)
    assert label_of(annotation_class=Toaster) in {
        place.label for place in toaster_scene.furniture
    }


def test_kitchen_environment_filters_part_whole_furniture_subparts(
    kitchen_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    Part-whole subparts of a kitchen island are excluded from standalone furniture while
    sinks, ovens and the island itself stay.
    """
    counter_tops = [
        place
        for place in kitchen_scene.furniture
        if place.label == label_of(annotation_class=CounterTop)
    ]
    labels = {place.label for place in kitchen_scene.furniture}

    assert len(counter_tops) == 1
    assert len(kitchen_scene.furniture) == 18
    assert {
        label_of(annotation_class=Sink),
        label_of(annotation_class=Oven),
        label_of(annotation_class=KitchenIsland),
    } <= labels


def test_room_with_walls_and_doors_uses_room_type() -> None:
    """
    A room annotated with :class:`RoomWithWallsAndDoors` reads its kind from
    :attr:`room_type`.
    """
    world = World.create_with_root_body(root_body_name="room_type_world")
    with world.modify_world():
        floor_body = Body(name=PrefixedName("room|floor"))
        world.add_connection(
            FixedConnection.create_with_dofs(
                world=world, parent=world.root, child=floor_body
            )
        )
        floor = Floor(root=floor_body)
        world.add_semantic_annotation(floor)
        world.add_semantic_annotation(
            RoomWithWallsAndDoors(floor=floor, room_type="Kitchen")
        )
    scene = GeneralPurposeServiceRobotScene.from_world(world=world)

    assert scene.rooms[0].kind is RoomKind.KITCHEN


# %% ontology categories
def test_scene_objects_carry_cram_ontology_category_labels(
    house_scenes: list[GeneralPurposeServiceRobotScene],
    kitchen_scene: GeneralPurposeServiceRobotScene,
) -> None:
    """
    Scene objects from loaded maps and object spawning carry CRAM ontology superclass
    labels derived from semantic annotations.
    """
    scene_objects = tuple(
        scene_object for scene in house_scenes for scene_object in scene.objects
    )
    assert any(scene_object.category_labels for scene_object in scene_objects)
    assert SceneReader.read_category_labels(annotation_type=Apple) == (
        "fruit",
        "produce",
        "food",
    )
    assert SceneReader.read_category_labels(annotation_type=Mug) == (
        "drinking_container",
        "container",
        "tableware",
    )
    spawned_scene = SituationPerturber().spawn_objects(
        scene=kitchen_scene, random_number_generator=Random(1)
    )
    assert spawned_scene.objects
    assert all(scene_object.category_labels for scene_object in spawned_scene.objects)


# %% world annotations
def test_every_identifier_stands_for_the_annotation_it_was_read_from(
    house_sources: list[MeshlessProcthorWorldSource],
) -> None:
    """
    Each room, floor, piece of furniture and object of a house stands for its own
    annotation of the world: a room of its kind with its floor, and furniture and objects
    of their type below the floor of their room or their place.
    """
    world = house_sources[0].create_world()
    reader = SceneReader(world=world)
    scene = reader.read_scene()
    annotations = scene.semantic_annotations
    entities = (*scene.rooms, *scene.floors, *scene.furniture, *scene.objects)

    assert set(annotations) == {entity.identifier for entity in entities}
    assert {id(annotation) for annotation in annotations.values()} <= {
        id(annotation) for annotation in world.semantic_annotations
    }
    assert len({id(annotation) for annotation in annotations.values()}) == len(entities)
    rooms = {
        identifier: annotation
        for identifier, annotation in annotations.items()
        if isinstance(annotation, Room)
    }
    body_annotations = {
        identifier: annotation
        for identifier, annotation in annotations.items()
        if isinstance(annotation, HasRootBody)
    }
    assert set(rooms) == {room.identifier for room in scene.rooms}
    assert set(body_annotations) == {
        entity.identifier
        for entity in (*scene.floors, *scene.furniture, *scene.objects)
    }
    for room in scene.rooms:
        assert RoomKind.from_room(room=rooms[room.identifier]) is room.kind
    for floor in scene.floors:
        assert rooms[floor.room_identifier].floor is body_annotations[floor.identifier]
    for place in scene.furniture:
        annotation = body_annotations[place.identifier]
        assert label_of_annotation(annotation=annotation) == place.label
        assert any(
            ancestor is rooms[place.room_identifier].floor.root
            for ancestor in reader.walk_up(body=annotation.root)
        )
    for scene_object in scene.objects:
        annotation = body_annotations[scene_object.identifier]
        assert label_of_annotation(annotation=annotation) == scene_object.label
        assert any(
            ancestor is body_annotations[scene_object.place_identifier].root
            for ancestor in reader.walk_up(body=annotation.root)
        )
