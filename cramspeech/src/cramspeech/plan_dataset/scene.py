"""
The scene of a map: its rooms, the furniture and floors the robot can go to, and the
objects on them, each with a short identifier and the words a person uses for it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from uuid import UUID

from krrood.code_generation.naming import to_snake_case
from krrood.entity_query_language.verbalization.morphology import ensure_plural
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.datastructures.variables import SpatialVariables
from semantic_digital_twin.semantic_annotations.mixins import (
    HasDoors,
    HasDrawers,
    HasMovableJoint,
    HasRootBody,
    HasSeatPlaces,
    HasSupportingSurface,
    IsGraspable,
    IsStorageSpace,
    PartWholeRelationship,
)
from semantic_digital_twin.semantic_annotations.natural_language import (
    NaturalLanguageDescription,
    NaturalLanguageWithTypeDescription,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bed,
    CoffeeMachine,
    Door,
    DoubleDoor,
    Drawer,
    Floor,
    Furniture,
    Handle,
    Oven,
    Rim,
    Room,
    RoomWithWallsAndDoors,
    Shelf,
    ShelfLayer,
    Sink,
    Toaster,
    TrashCan,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
    SemanticAnnotation,
)
from random_events.product_algebra import Event
from typing_extensions import Iterator

from cramspeech.plan_dataset.exceptions import (
    UnknownRoomKind,
    UnresolvableRoomMembership,
)


# %% scene entities
class DescriptorObjectWord(StrEnum):
    """
    The words that name any object.
    """

    OBJECT = "object"
    """
    Any object, as the official command generator says it.
    """

    SOMETHING = "something"
    """
    Any object, as an operator says it who does not care which.
    """


class RoomKind(StrEnum):
    """
    The kinds of rooms a scene tells apart, with the words a person uses for them.
    """

    KITCHEN = "kitchen"
    """
    A room to cook in.
    """

    LIVING_ROOM = "living room"
    """
    A room to sit in.
    """

    BEDROOM = "bedroom"
    """
    A room to sleep in.
    """

    BATHROOM = "bathroom"
    """
    A room to wash in.
    """

    OFFICE = "office"
    """
    A room to work in.
    """

    APARTMENT = "apartment"
    """
    The one room of a map that has no rooms of its own.
    """

    @classmethod
    def from_room(cls, *, room: Room) -> RoomKind:
        """
        :param room: The annotation of a room.
        :return: Its kind, read from its class, its room type or its name.
        :raises UnknownRoomKind: If the room is of none of the kinds.
        """
        if isinstance(room, RoomWithWallsAndDoors) and room.room_type:
            text = room.room_type
        elif type(room) in (Room, RoomWithWallsAndDoors):
            text = room.name.name
        else:
            text = type(room).__name__
        spelling = to_snake_case(text).replace("_", "")
        for kind in cls:
            if kind.value.replace(" ", "") == spelling:
                return kind
        raise UnknownRoomKind(room_name=text)


@dataclass(frozen=True, kw_only=True)
class SceneEntity:
    """
    Anything of the scene a person can name: a room, a place or an object.
    """

    identifier: str
    """
    The short name the plans use, such as ``living_room_1`` or ``apple_1``.
    """

    label: str
    """
    The words a person uses for it, which the identifier spells with a running number.
    """


@dataclass(frozen=True, kw_only=True)
class SceneRoom(SceneEntity):
    """
    A room of the scene.
    """

    kind: RoomKind
    """
    What the room is for.
    """


@dataclass(frozen=True, kw_only=True)
class ScenePlace(SceneEntity):
    """
    A piece of furniture or a floor, where objects can lie.
    """

    room_identifier: str
    """
    The room the place is in.
    """


@dataclass(frozen=True, kw_only=True)
class SceneObject(SceneEntity):
    """
    An object the robot can pick up.
    """

    place_identifier: str
    """
    The place the object lies on or in.
    """

    category_labels: tuple[str, ...] = ()
    """
    The ontology category labels of the object in snake case.
    """

    @cached_property
    def spoken_names(self) -> frozenset[str]:
        """
        Every word group a person names the object by: any object, its label and its
        categories, singular and plural.
        """
        names = {
            self.label.casefold(),
            *(label.replace("_", " ").casefold() for label in self.category_labels),
        }
        return frozenset(
            {*DescriptorObjectWord, *names, *(ensure_plural(name) for name in names)}
        )

    def matches_words(self, *, words: str) -> bool:
        """
        :param words: Spoken words for objects.
        :return: Whether the words name this object.
        """
        return words.casefold() in self.spoken_names


@dataclass(kw_only=True)
class EntityNamer:
    """
    Names the entities of one scene after their type, with a running number per type so
    that no two entities share an identifier.
    """

    counts: dict[str, int] = field(default_factory=dict)
    """
    How many entities of each label have been named.
    """

    def name_entity(self, *, type_name: str) -> SceneEntity:
        """
        :param type_name: The name of the entity's class, or the words for its kind.
        :return: Its label, such as ``laundry hamper``, and its identifier, such as
            ``laundry_hamper_2``.
        """
        label = to_snake_case(type_name).replace("_", " ")
        self.counts[label] = self.counts.get(label, 0) + 1
        return SceneEntity(
            identifier=f"{label.replace(' ', '_')}_{self.counts[label]}", label=label
        )


# %% scene
@dataclass(frozen=True, kw_only=True)
class GeneralPurposeServiceRobotScene:
    """
    What a robot knows of a map before it looks: where the rooms, furniture and objects
    are, and which furniture opens.
    """

    rooms: tuple[SceneRoom, ...]
    """
    The rooms of the map.
    """

    furniture: tuple[ScenePlace, ...]
    """
    The furniture that objects lie on or in.
    """

    floors: tuple[ScenePlace, ...]
    """
    The floor of each room, where objects lie that belong to no furniture.
    """

    objects: tuple[SceneObject, ...]
    """
    The objects the robot can pick up.
    """

    openable_place_identifiers: frozenset[str]
    """
    The identifiers of the furniture that has doors or drawers to open.
    """

    supporting_surface_place_identifiers: frozenset[str]
    """
    The identifiers of the furniture that carries objects on a supporting surface.
    """

    seat_place_identifiers: frozenset[str]
    """
    The identifiers of the furniture a person sits on.
    """

    semantic_annotations: dict[str, SemanticAnnotation] = field(
        default_factory=dict, compare=False
    )
    """
    The annotation of the world each identifier stands for.

    Spawned objects, and the room and the floor of a map without rooms, have none.
    """

    @cached_property
    def location_identifiers(self) -> frozenset[str]:
        """
        The identifiers the robot can navigate to.
        """
        return frozenset(
            entity.identifier for entity in (*self.rooms, *self.furniture, *self.floors)
        )

    @cached_property
    def location_rooms(self) -> dict[str, str]:
        """
        The identifier of the room of every location, keyed by the location.
        """
        return {room.identifier: room.identifier for room in self.rooms} | {
            place.identifier: place.room_identifier
            for place in (*self.furniture, *self.floors)
        }

    @cached_property
    def objects_by_identifier(self) -> dict[str, SceneObject]:
        """
        Every object, keyed by its identifier.
        """
        return {scene_object.identifier: scene_object for scene_object in self.objects}

    @cached_property
    def label_counts(self) -> Counter[str]:
        """
        How many rooms, pieces of furniture and objects are called each label.
        """
        return Counter(
            entity.label for entity in (*self.rooms, *self.furniture, *self.objects)
        )

    @cached_property
    def bed_place_identifiers(self) -> frozenset[str]:
        """
        The identifiers of the beds.
        """
        label = EntityNamer().name_entity(type_name=Bed.__name__).label
        return frozenset(
            place.identifier for place in self.furniture if place.label == label
        )

    @cached_property
    def person_place_identifiers(self) -> frozenset[str]:
        """
        The identifiers of the furniture a person sits on, lies on or stands at: seats,
        beds and surfaces that do not open.
        """
        return (
            self.seat_place_identifiers
            | self.bed_place_identifiers
            | self.supporting_surface_place_identifiers
        ) - self.openable_place_identifiers

    @classmethod
    def from_world(cls, *, world: World) -> GeneralPurposeServiceRobotScene:
        """
        :param world: A map of the semantic digital twin.
        :return: The scene the map describes.
        :raises UnresolvableRoomMembership: If a piece of furniture stands in no single
            room.
        """
        return SceneReader(world=world).read_scene()


# %% reading a world
@dataclass(kw_only=True)
class SceneReader:
    """
    Reads the scene out of a world: first its rooms, then the furniture in them, then
    the objects on the furniture.
    """

    world: World
    """
    The map to read.
    """

    namer: EntityNamer = field(default_factory=EntityNamer)
    """
    Names every entity of the scene.
    """

    rooms: list[SceneRoom] = field(default_factory=list)
    """
    The rooms read so far.
    """

    rooms_by_floor_identifier: dict[UUID, SceneRoom] = field(default_factory=dict)
    """
    The room each floor body belongs to.
    """

    floors_by_room_identifier: dict[str, ScenePlace] = field(default_factory=dict)
    """
    The floor of each room.
    """

    places_by_body_identifier: dict[UUID, ScenePlace] = field(default_factory=dict)
    """
    The furniture or floor each body stands for.
    """

    semantic_annotations: dict[str, SemanticAnnotation] = field(default_factory=dict)
    """
    The annotation of the world each identifier read so far stands for.
    """

    @classproperty
    def furniture_types(cls) -> tuple[type, ...]:
        """
        The annotations whose bodies are furniture.
        """
        return (
            Furniture,
            HasSupportingSurface,
            IsStorageSpace,
            HasSeatPlaces,
            Sink,
            Oven,
            CoffeeMachine,
            Toaster,
            NaturalLanguageDescription,
        )

    @classproperty
    def not_furniture_types(cls) -> tuple[type, ...]:
        """
        The annotations that look like furniture but are floors, parts of furniture or
        objects.
        """
        return (Floor, ShelfLayer, IsGraspable)

    @classproperty
    def not_object_types(cls) -> tuple[type, ...]:
        """
        The graspable annotations that are parts of furniture instead of objects.
        """
        return (Handle, Door, DoubleDoor, Drawer, Rim, Furniture, HasMovableJoint)

    @cached_property
    def structural_subpart_body_identifiers(self) -> frozenset[UUID]:
        """
        The root body identifiers of structural parts of another annotation, excluding
        sinks.
        """
        return frozenset(
            part.root.id
            for whole in self.world.get_semantic_annotations_by_type(
                PartWholeRelationship
            )
            for part in whole.parts
            if isinstance(part, HasRootBody) and not isinstance(part, Sink)
        )

    @cached_property
    def floor_regions(self) -> dict[UUID, Event]:
        """
        The ground each floor body covers, by the identifier of the body.
        """
        world_root = self.world.root
        if world_root is None:
            return {}
        return {
            room.floor.root.id: room.floor.root.collision.as_bounding_box_collection_in_frame(
                world_root
            ).event.marginal(SpatialVariables.xy)
            for room in self.world.get_semantic_annotations_by_type(Room)
        }

    def read_scene(self) -> GeneralPurposeServiceRobotScene:
        """
        :return: The scene of the world.
        """
        self.read_rooms()
        furniture_annotations = [
            annotation
            for annotation in self.world.get_semantic_annotations_by_type(HasRootBody)
            if self.is_furniture(annotation=annotation)
        ]
        furniture = tuple(
            self.read_furniture(annotation=annotation)
            for annotation in furniture_annotations
        )
        objects = tuple(
            self.read_object(annotation=annotation)
            for annotation in self.world.get_semantic_annotations_by_type(HasRootBody)
            if self.is_object(annotation=annotation)
        )
        return GeneralPurposeServiceRobotScene(
            rooms=tuple(self.rooms),
            furniture=furniture,
            floors=tuple(self.floors_by_room_identifier.values()),
            objects=objects,
            openable_place_identifiers=frozenset(
                place.identifier
                for place, annotation in zip(furniture, furniture_annotations)
                if isinstance(annotation, (HasDoors, HasDrawers))
                and not isinstance(annotation, Shelf)
            ),
            supporting_surface_place_identifiers=frozenset(
                place.identifier
                for place, annotation in zip(furniture, furniture_annotations)
                if isinstance(annotation, HasSupportingSurface)
                and not isinstance(annotation, TrashCan)
            ),
            seat_place_identifiers=frozenset(
                place.identifier
                for place, annotation in zip(furniture, furniture_annotations)
                if isinstance(annotation, HasSeatPlaces)
            ),
            semantic_annotations=self.semantic_annotations,
        )

    def is_furniture(self, *, annotation: HasRootBody) -> bool:
        """
        :param annotation: An annotation of the world.
        :return: Whether its body is standalone furniture.
        """
        return (
            isinstance(annotation, self.furniture_types)
            and not isinstance(annotation, self.not_furniture_types)
            and annotation.root.id not in self.structural_subpart_body_identifiers
        )

    def is_object(self, *, annotation: HasRootBody) -> bool:
        """
        :param annotation: An annotation of the world.
        :return: Whether its body is an object the robot can pick up.
        """
        return isinstance(annotation, IsGraspable) and not isinstance(
            annotation, self.not_object_types
        )

    def read_rooms(self) -> None:
        """
        Name the rooms of the world with their floors, or a single room with a floor of
        its own where the world has no rooms.

        :raises UnknownRoomKind: If a room is of none of the known kinds.
        """
        for room in self.world.get_semantic_annotations_by_type(Room):
            scene_room = self.name_room(kind=RoomKind.from_room(room=room))
            self.semantic_annotations[scene_room.identifier] = room
            self.rooms_by_floor_identifier[room.floor.root.id] = scene_room
            self.name_floor(room=scene_room, floor=room.floor)
        if not self.rooms:
            self.name_floor(room=self.name_room(kind=RoomKind.APARTMENT), floor=None)

    def name_room(self, *, kind: RoomKind) -> SceneRoom:
        """
        :param kind: What the room is for.
        :return: The room, which is also added to the rooms read so far.
        """
        name = self.namer.name_entity(type_name=kind.value)
        room = SceneRoom(identifier=name.identifier, kind=kind, label=name.label)
        self.rooms.append(room)
        return room

    def name_floor(self, *, room: SceneRoom, floor: Floor | None) -> None:
        """
        Give a room its floor as a place.

        :param room: The room the floor is in.
        :param floor: The annotation of the floor, or none for a room that has none.
        """
        name = self.namer.name_entity(type_name=Floor.__name__)
        place = ScenePlace(
            identifier=name.identifier,
            label=name.label,
            room_identifier=room.identifier,
        )
        self.floors_by_room_identifier[room.identifier] = place
        if floor is not None:
            self.places_by_body_identifier[floor.root.id] = place
            self.semantic_annotations[place.identifier] = floor

    def read_furniture(self, *, annotation: HasRootBody) -> ScenePlace:
        """
        :param annotation: The annotation of a piece of furniture.
        :return: The furniture as a place, which objects on its body are found on.
        """
        name = self.namer.name_entity(
            type_name=self.read_type_name(annotation=annotation)
        )
        place = ScenePlace(
            identifier=name.identifier,
            label=name.label,
            room_identifier=self.find_room(body=annotation.root).identifier,
        )
        self.places_by_body_identifier[annotation.root.id] = place
        self.semantic_annotations[place.identifier] = annotation
        return place

    @staticmethod
    def read_category_labels(*, annotation_type: type) -> tuple[str, ...]:
        """
        :param annotation_type: The semantic annotation class of an object.
        :return: The ontology superclass labels of the class in snake case.
        """
        return tuple(
            to_snake_case(base.__name__)
            for base in annotation_type.__mro__[1:]
            if base.__module__ == Floor.__module__
        )

    def read_object(self, *, annotation: HasRootBody) -> SceneObject:
        """
        :param annotation: The annotation of an object.
        :return: The object on the nearest furniture below its body, or on the floor of
            its room.
        """
        name = self.namer.name_entity(
            type_name=self.read_type_name(annotation=annotation)
        )
        self.semantic_annotations[name.identifier] = annotation
        return SceneObject(
            identifier=name.identifier,
            label=name.label,
            place_identifier=self.find_place(body=annotation.root).identifier,
            category_labels=self.read_category_labels(annotation_type=type(annotation)),
        )

    @staticmethod
    def read_type_name(*, annotation: HasRootBody) -> str:
        """
        :param annotation: The annotation of furniture or an object.
        :return: The type it models, which is the type its description names where it
            only describes one.
        """
        if (
            isinstance(annotation, NaturalLanguageWithTypeDescription)
            and annotation.type_description is not None
        ):
            return annotation.type_description
        if isinstance(annotation, NaturalLanguageDescription):
            return annotation.description
        return type(annotation).__name__

    def walk_up(
        self, *, body: KinematicStructureEntity
    ) -> Iterator[KinematicStructureEntity]:
        """
        :param body: A body of the world.
        :return: The body and each body above it, up to the root of the world.
        """
        entity: KinematicStructureEntity | None = body
        while entity is not None:
            yield entity
            entity = self.world.compute_parent_kinematic_structure_entity(entity)

    def find_room(self, *, body: Body) -> SceneRoom:
        """
        :param body: A body of the world.
        :return: The room of the floor the body is attached to, or else the room whose
            floor lies under the body.
        :raises UnresolvableRoomMembership: If the body lies over no floor, or over
            several.
        """
        for ancestor in self.walk_up(body=body):
            if ancestor.id in self.rooms_by_floor_identifier:
                return self.rooms_by_floor_identifier[ancestor.id]
        if not self.rooms_by_floor_identifier:
            return self.rooms[0]
        x, y = body.global_pose.to_np()[:2, 3]
        matching_rooms = tuple(
            self.rooms_by_floor_identifier[floor_identifier]
            for floor_identifier, region in self.floor_regions.items()
            if region.contains((float(x), float(y)))
        )
        if len(matching_rooms) != 1:
            raise UnresolvableRoomMembership(
                entity_name=body.name.name,
                matching_room_identifiers=tuple(
                    room.identifier for room in matching_rooms
                ),
            )
        return matching_rooms[0]

    def find_place(self, *, body: Body) -> ScenePlace:
        """
        :param body: The body of an object.
        :return: The furniture or floor the body is attached to, or else the floor of
            the room it lies in.
        """
        for ancestor in self.walk_up(body=body):
            if ancestor.id in self.places_by_body_identifier:
                return self.places_by_body_identifier[ancestor.id]
        return self.floors_by_room_identifier[self.find_room(body=body).identifier]
