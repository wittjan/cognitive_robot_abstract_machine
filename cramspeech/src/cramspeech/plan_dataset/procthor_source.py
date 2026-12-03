"""
ProcTHOR houses as worlds without geometry: only the bodies and annotations the
dataset generator reads, built in a few milliseconds.
"""

from __future__ import annotations

import gzip
import inspect
import json
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from pathlib import Path

from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations import semantic_annotations
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.natural_language import (
    NaturalLanguageDescription,
    NaturalLanguageWithTypeDescription,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Armchair,
    Floor,
    Knife,
    Room,
    SaltContainer,
    Sponge,
    TrashCan,
    TumbleDryer,
)
from cramspeech.plan_dataset.exceptions import UnknownProcthorType
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_source import WorldSource
from typing_extensions import Any, Callable, Iterator, Self


# %% ProcTHOR vocabulary
class ProcthorJsonKey(StrEnum):
    """
    The keys of a ProcTHOR house that the source reads.
    """

    ROOMS = "rooms"
    """
    The list of the rooms of a house.
    """

    OBJECTS = "objects"
    """
    The list of the top-level objects of a house.
    """

    IDENTIFIER = "id"
    """
    The identifier of a room or an object, which starts with its type.
    """

    ROOM_TYPE = "roomType"
    """
    The kind of a room.
    """

    CHILDREN = "children"
    """
    The objects that stand on or in an object.
    """


class NonInteractiveProcthorType(StrEnum):
    """
    Types of ProcTHOR objects the robot never acts on, dropped together with their
    children.
    """

    PAINTING = "Painting"
    """
    A painting on a wall.
    """

    FLOOR_LAMP = "FloorLamp"
    """
    A lamp that stands on the floor.
    """

    DESK_LAMP = "DeskLamp"
    """
    A lamp that stands on a desk.
    """

    FAUCET = "Faucet"
    """
    A tap above a sink.
    """

    PLUNGER = "Plunger"
    """
    A plunger next to a toilet.
    """

    ROOM_DECOR = "RoomDecor"
    """
    A decoration of a room.
    """

    TABLE_TOP_DECOR = "TableTopDecor"
    """
    A decoration on a table.
    """

    TOILET = "Toilet"
    """
    A toilet, which no annotation of the semantic digital twin models.
    """

    TOILET_PAPER = "ToiletPaper"
    """
    A roll of toilet paper.
    """

    PAPER_TOWEL_ROLL = "PaperTowelRoll"
    """
    A roll of paper towels.
    """

    DESKTOP = "Desktop"
    """
    A desktop computer.
    """


class RenamedProcthorType(StrEnum):
    """
    Types of ProcTHOR objects that an annotation of another name models.
    """

    ARM_CHAIR = "ArmChair"
    """
    Modeled by :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.Armchair`.
    """

    GARBAGE_CAN = "GarbageCan"
    """
    Modeled by :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.TrashCan`.
    """

    CLOTHES_DRYER = "ClothesDryer"
    """
    Modeled by :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.TumbleDryer`.
    """

    BUTTER_KNIFE = "ButterKnife"
    """
    Modeled by :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.Knife`.
    """

    SALT_SHAKER = "SaltShaker"
    """
    Modeled by :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.SaltContainer`.
    """

    DISH_SPONGE = "DishSponge"
    """
    Modeled by :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.Sponge`.
    """


class DescribedFurnitureType(StrEnum):
    """
    Types of ProcTHOR furniture that no annotation models, so a description in natural
    language stands for them.
    """

    BED = "Bed"
    """
    A bed.
    """

    TELEVISION_STAND = "TVStand"
    """
    A stand a television stands on.
    """

    SHELVING_UNIT = "ShelvingUnit"
    """
    A shelf.
    """

    STOOL = "Stool"
    """
    A stool.
    """

    OTTOMAN = "Ottoman"
    """
    An ottoman.
    """

    SAFE = "Safe"
    """
    A safe.
    """

    TELEVISION = "Television"
    """
    A television on the floor or on a stand.
    """


class SpelledProcthorType(StrEnum):
    """
    Types of ProcTHOR objects that the source treats on their own.
    """

    BOX = "Box"
    """
    A box, which is a place instead of an object when other objects stand in it.
    """

    BASKETBALL = "BasketBall"
    """
    A basketball, spelled as :attr:`NormalizedDescribedTypeName.BASKETBALL` in labels.
    """


class NormalizedDescribedTypeName(StrEnum):
    """
    Spellings substituted for ProcTHOR type names so labels read naturally.
    """

    BASKETBALL = "Basketball"
    """
    Replaces ``BasketBall``, which otherwise splits into two words.
    """


class CompressionSuffix(StrEnum):
    """
    The file suffixes that tell how a house file is compressed.
    """

    GZIP = ".gz"
    """
    A file compressed with gzip.
    """


# %% records
@dataclass(frozen=True, kw_only=True)
class ProcthorObjectRecord:
    """
    One object of a ProcTHOR house with the objects that stand on or in it.
    """

    type_name: str
    """
    The ProcTHOR type, which is the part of the identifier before the first ``|``.
    """

    identifier: str
    """
    The identifier of the object in its house.
    """

    room_number: int
    """
    The number of the room the object stands in.
    """

    children: tuple[ProcthorObjectRecord, ...]
    """
    The objects that stand on or in this one.
    """

    @classmethod
    def from_json(cls, *, payload: dict[str, Any]) -> ProcthorObjectRecord:
        """
        :param payload: An object of a ProcTHOR house.
        :return: The record of the object and of its children.
        """
        identifier = payload[ProcthorJsonKey.IDENTIFIER]
        type_name, *segments = identifier.split("|")
        return cls(
            type_name=type_name,
            identifier=identifier,
            room_number=next(int(segment) for segment in segments if segment.isdigit()),
            children=tuple(
                cls.from_json(payload=child)
                for child in payload.get(ProcthorJsonKey.CHILDREN, ())
            ),
        )


@dataclass(frozen=True, kw_only=True)
class ProcthorRoomRecord:
    """
    One room of a ProcTHOR house.
    """

    type_name: str
    """
    The ProcTHOR kind of the room, such as ``Kitchen``.
    """

    identifier: str
    """
    The identifier of the room, which ends with its number.
    """

    room_number: int
    """
    The number the objects in this room name in their identifiers.
    """

    @classmethod
    def from_json(cls, *, payload: dict[str, Any]) -> ProcthorRoomRecord:
        """
        :param payload: A room of a ProcTHOR house.
        :return: The record of the room.
        """
        identifier = payload[ProcthorJsonKey.IDENTIFIER]
        return cls(
            type_name=payload[ProcthorJsonKey.ROOM_TYPE],
            identifier=identifier,
            room_number=int(identifier.split("|")[-1]),
        )


# %% world source
@dataclass(kw_only=True)
class MeshlessProcthorWorldSource(WorldSource):
    """
    A ProcTHOR house that becomes a world of rooms, furniture and objects without
    geometry. Every object that is neither modeled, furniture nor non-interactive is
    described as an object that lies where it is found.
    """

    name: str
    """
    The name of the created world.
    """

    house: dict[str, Any]
    """
    The house as ProcTHOR writes it in JSON.
    """

    @classmethod
    def read_houses(cls, *, file_path: Path) -> Iterator[Self]:
        """
        :param file_path: A JSON Lines file of houses, compressed with gzip if it ends
            in ``.gz``.
        :return: One source per house of the file, in file order, each read only when
            it is asked for.
        """
        opener = gzip.open if file_path.suffix == CompressionSuffix.GZIP else open
        with opener(file_path, "rt") as lines:
            for index, line in enumerate(lines):
                yield cls(name=f"house_{index}", house=json.loads(line))

    @staticmethod
    def read_annotation_classes(*, base: type) -> dict[str, type]:
        """
        :param base: The class every returned annotation derives from.
        :return: The annotations of that kind that the semantic digital twin defines, by
            class name.
        """
        return {
            name: annotation_class
            for name, annotation_class in inspect.getmembers(
                semantic_annotations, inspect.isclass
            )
            if issubclass(annotation_class, base)
            and annotation_class.__module__ == semantic_annotations.__name__
        }

    @classproperty
    @memoize
    def modeled_annotation_classes(cls) -> dict[str, type[HasRootBody]]:
        """
        The annotation of the semantic digital twin that models each ProcTHOR type it
        can, which is the annotation of the same name unless the type is renamed.
        """
        renamed: dict[str, type[HasRootBody]] = {
            RenamedProcthorType.ARM_CHAIR: Armchair,
            RenamedProcthorType.GARBAGE_CAN: TrashCan,
            RenamedProcthorType.CLOTHES_DRYER: TumbleDryer,
            RenamedProcthorType.BUTTER_KNIFE: Knife,
            RenamedProcthorType.SALT_SHAKER: SaltContainer,
            RenamedProcthorType.DISH_SPONGE: Sponge,
        }
        return cls.read_annotation_classes(base=HasRootBody) | renamed

    @classproperty
    @memoize
    def room_annotation_classes(cls) -> dict[str, type[Room]]:
        """
        The annotation of each kind of room a ProcTHOR house has.
        """
        return cls.read_annotation_classes(base=Room)

    def create_world(self) -> World:
        """
        :return: A world with the rooms of the house, each with a floor, and below the
            floors the furniture and objects the robot can act on.
        :raises UnknownProcthorType: If a room of the house has no annotation.
        """
        rooms = [
            ProcthorRoomRecord.from_json(payload=payload)
            for payload in self.house[ProcthorJsonKey.ROOMS]
        ]
        for room in rooms:
            if room.type_name not in self.room_annotation_classes:
                raise UnknownProcthorType(
                    type_name=room.type_name, entity_identifier=room.identifier
                )
        root_body = Body(name=PrefixedName(self.name))
        world = World()
        with world.modify_world():
            world.add_body(root_body)
            floor_bodies = {
                room.room_number: self.add_room(
                    world=world, room=room, root_body=root_body
                )
                for room in rooms
            }
            for payload in self.house[ProcthorJsonKey.OBJECTS]:
                record = ProcthorObjectRecord.from_json(payload=payload)
                self.add_object(
                    world=world,
                    record=record,
                    parent_body=floor_bodies[record.room_number],
                )
        return world

    def add_room(
        self, *, world: World, room: ProcthorRoomRecord, root_body: Body
    ) -> Body:
        """
        Add a room with its floor to a world.

        :param world: The world, which is being modified.
        :param room: The room to add, of a known kind.
        :param root_body: The root body of the world.
        :return: The body of the floor of the room.
        """
        floor_body = self.add_body(
            world=world, name=f"{room.identifier}|floor", parent_body=root_body
        )
        floor = Floor(root=floor_body)
        world.add_semantic_annotation(floor)
        world.add_semantic_annotation(
            self.room_annotation_classes[room.type_name](floor=floor)
        )
        return floor_body

    def add_object(
        self, *, world: World, record: ProcthorObjectRecord, parent_body: Body
    ) -> None:
        """
        Add an object and the objects on it to a world, unless the robot never acts on
        its type.

        :param world: The world, which is being modified.
        :param record: The object to add.
        :param parent_body: The body the object is attached to.
        """
        if record.type_name in NonInteractiveProcthorType:
            return
        body = self.add_body(
            world=world, name=record.identifier, parent_body=parent_body
        )
        world.add_semantic_annotation(
            self.find_annotation_factory(record=record)(root=body)
        )
        for child in record.children:
            self.add_object(world=world, record=child, parent_body=body)

    @staticmethod
    def add_body(*, world: World, name: str, parent_body: Body) -> Body:
        """
        Add a body to a world, fixed to another body.

        :param world: The world, which is being modified.
        :param name: The name of the new body.
        :param parent_body: The body the new body is fixed to.
        :return: The new body.
        """
        body = Body(name=PrefixedName(name))
        world.add_connection(
            FixedConnection.create_with_dofs(
                world=world, parent=parent_body, child=body
            )
        )
        return body

    def find_annotation_factory(
        self, *, record: ProcthorObjectRecord
    ) -> Callable[..., HasRootBody]:
        """
        :param record: An object of the house.
        :return: What makes the annotation of the object's body from the body: the class
            that models the type, a description in natural language of a place, or a
            typed description of an object.
        """
        type_name = record.type_name
        if type_name in self.modeled_annotation_classes:
            return self.modeled_annotation_classes[type_name]
        holds_objects = type_name == SpelledProcthorType.BOX and any(
            child.type_name not in NonInteractiveProcthorType
            for child in record.children
        )
        if holds_objects or type_name in DescribedFurnitureType:
            return partial(NaturalLanguageDescription, description=type_name)
        display_name = (
            NormalizedDescribedTypeName.BASKETBALL
            if type_name == SpelledProcthorType.BASKETBALL
            else type_name
        )
        return partial(
            NaturalLanguageWithTypeDescription,
            description=display_name,
            type_description=display_name,
        )
