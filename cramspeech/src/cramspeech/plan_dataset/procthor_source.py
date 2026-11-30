"""
ProcTHOR houses as worlds without geometry: only the bodies and annotations the
dataset generator reads, built in a few milliseconds.
"""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from pathlib import Path

from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.adapters.procthor.procthor_parser import (
    unity_to_semantic_digital_twin_transform,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.natural_language import (
    NaturalLanguageDescription,
    NaturalLanguageWithTypeDescription,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Apple,
    Armchair,
    Bathroom,
    Bedroom,
    Book,
    Bottle,
    Bowl,
    Bread,
    Chair,
    CoffeeMachine,
    CoffeeTable,
    Cloth,
    CounterTop,
    Cup,
    Desk,
    DiningTable,
    Dresser,
    Floor,
    Fork,
    Fridge,
    Kettle,
    Kitchen,
    Knife,
    Lettuce,
    LivingRoom,
    Microwave,
    Mug,
    Pan,
    Pen,
    Pencil,
    Plate,
    Pot,
    Potato,
    SaltContainer,
    SideTable,
    Sink,
    Sofa,
    SoapBottle,
    Spoon,
    SprayBottle,
    Sponge,
    Statue,
    Toaster,
    Tomato,
    TrashCan,
    TumbleDryer,
    Vase,
    WashingMachine,
    WineBottle,
)
from cramspeech.plan_dataset.exceptions import UnknownProcthorType
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_source import WorldSource
from typing_extensions import Any, Callable, Iterator, Self, Sequence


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

    FLOOR_POLYGON = "floorPolygon"
    """
    The corners of the floor of a room.
    """

    POSITION = "position"
    """
    Where an object stands, in Unity's world frame.
    """

    ROTATION = "rotation"
    """
    How an object is turned, in degrees around each Unity axis.
    """

    CHILDREN = "children"
    """
    The objects that stand on or in an object.
    """

    X = "x"
    """
    The first coordinate of a position or rotation.
    """

    Y = "y"
    """
    The second coordinate of a position or rotation, which points up.
    """

    Z = "z"
    """
    The third coordinate of a position or rotation.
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


class DescribedObjectType(StrEnum):
    """
    Types of ProcTHOR objects that no annotation models, so a typed description in
    natural language stands for them. At the top level of a house these lie on the
    floor of their room.
    """

    BOOTS = "Boots"
    """
    Boots on the floor.
    """

    DOG_BED = "DogBed"
    """
    A dog bed on the floor.
    """

    GARBAGE_BAG = "GarbageBag"
    """
    A garbage bag on the floor.
    """

    LAUNDRY_HAMPER = "LaundryHamper"
    """
    A laundry hamper on the floor.
    """

    VACUUM_CLEANER = "VacuumCleaner"
    """
    A vacuum cleaner on the floor.
    """

    CART = "Cart"
    """
    A cart on the floor.
    """

    BASEBALL_BAT = "BaseballBat"
    """
    A baseball bat.
    """

    BASKETBALL = "BasketBall"
    """
    A basketball.
    """

    HOUSE_PLANT = "HousePlant"
    """
    A house plant.
    """

    BOX = "Box"
    """
    A box, which is a place instead when other objects stand in it.
    """

    PEPPER_SHAKER = "PepperShaker"
    """
    A pepper shaker.
    """

    ALARM_CLOCK = "AlarmClock"
    """
    An alarm clock.
    """

    CELL_PHONE = "CellPhone"
    """
    A cell phone.
    """

    REMOTE_CONTROL = "RemoteControl"
    """
    A remote control.
    """

    PILLOW = "Pillow"
    """
    A pillow.
    """

    LAPTOP = "Laptop"
    """
    A laptop.
    """

    EGG = "Egg"
    """
    An egg.
    """

    CREDIT_CARD = "CreditCard"
    """
    A credit card.
    """

    KEY_CHAIN = "KeyChain"
    """
    A key chain.
    """

    CANDLE = "Candle"
    """
    A candle.
    """

    WATCH = "Watch"
    """
    A watch.
    """

    TISSUE_BOX = "TissueBox"
    """
    A box of tissues.
    """

    SOAP_BAR = "SoapBar"
    """
    A bar of soap.
    """

    NEWSPAPER = "Newspaper"
    """
    A newspaper.
    """

    LADLE = "Ladle"
    """
    A ladle.
    """

    SPATULA = "Spatula"
    """
    A spatula.
    """

    CD = "CD"
    """
    A compact disc.
    """

    DUMBBELL = "Dumbbell"
    """
    A dumbbell.
    """

    TEDDY_BEAR = "TeddyBear"
    """
    A teddy bear.
    """

    TENNIS_RACKET = "TennisRacket"
    """
    A tennis racket.
    """


class CompressionSuffix(StrEnum):
    """
    The file suffixes that tell how a house file is compressed.
    """

    GZIP = ".gz"
    """
    A file compressed with gzip.
    """


class NormalizedDescribedTypeName(StrEnum):
    """
    Spellings substituted for ProcTHOR type names so labels read naturally.
    """

    BASKETBALL = "Basketball"
    """
    Replaces ``BasketBall``, which otherwise splits into two words.
    """


# %% records
@dataclass(frozen=True, kw_only=True)
class UnityPose:
    """
    A position and a rotation in Unity's left-handed frame, as a ProcTHOR house gives
    them.
    """

    x: float
    """
    The first coordinate, in meters.
    """

    y: float
    """
    The second coordinate, in meters, which points up.
    """

    z: float
    """
    The third coordinate, in meters.
    """

    rotation_x: float = 0.0
    """
    The rotation around the first axis, in degrees.
    """

    rotation_y: float = 0.0
    """
    The rotation around the second axis, in degrees.
    """

    rotation_z: float = 0.0
    """
    The rotation around the third axis, in degrees.
    """

    @property
    def world_transform(self) -> HomogeneousTransformationMatrix:
        """
        The pose in the right-handed frame of the semantic digital twin.
        """
        return unity_to_semantic_digital_twin_transform(
            HomogeneousTransformationMatrix.from_xyz_rpy(
                self.x,
                self.y,
                self.z,
                math.radians(self.rotation_x),
                math.radians(self.rotation_y),
                math.radians(self.rotation_z),
            )
        )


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

    pose: UnityPose
    """
    Where the object stands in the house.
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
        position = payload[ProcthorJsonKey.POSITION]
        rotation = payload[ProcthorJsonKey.ROTATION]
        return cls(
            type_name=type_name,
            identifier=identifier,
            room_number=next(int(segment) for segment in segments if segment.isdigit()),
            pose=UnityPose(
                x=position[ProcthorJsonKey.X],
                y=position[ProcthorJsonKey.Y],
                z=position[ProcthorJsonKey.Z],
                rotation_x=rotation[ProcthorJsonKey.X],
                rotation_y=rotation[ProcthorJsonKey.Y],
                rotation_z=rotation[ProcthorJsonKey.Z],
            ),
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

    center: UnityPose
    """
    The mean of the corners of the floor.
    """

    @classmethod
    def from_json(cls, *, payload: dict[str, Any]) -> ProcthorRoomRecord:
        """
        :param payload: A room of a ProcTHOR house.
        :return: The record of the room.
        """
        corners = payload[ProcthorJsonKey.FLOOR_POLYGON]
        identifier = payload[ProcthorJsonKey.IDENTIFIER]
        return cls(
            type_name=payload[ProcthorJsonKey.ROOM_TYPE],
            identifier=identifier,
            room_number=int(identifier.split("|")[-1]),
            center=UnityPose(
                x=sum(corner[ProcthorJsonKey.X] for corner in corners) / len(corners),
                y=sum(corner[ProcthorJsonKey.Y] for corner in corners) / len(corners),
                z=sum(corner[ProcthorJsonKey.Z] for corner in corners) / len(corners),
            ),
        )


# %% world source
@dataclass(kw_only=True)
class MeshlessProcthorWorldSource(WorldSource):
    """
    A ProcTHOR house that becomes a world of rooms, furniture and objects without
    geometry.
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

    @classproperty
    @memoize
    def modeled_annotation_classes(cls) -> dict[str, type[HasRootBody]]:
        """
        The annotation of the semantic digital twin that models each ProcTHOR type it
        can.
        """
        same_name = (
            Apple,
            Bottle,
            Book,
            Bowl,
            Bread,
            Chair,
            CoffeeMachine,
            CoffeeTable,
            Cloth,
            CounterTop,
            Cup,
            Desk,
            DiningTable,
            Dresser,
            Fork,
            Fridge,
            Kettle,
            Knife,
            Lettuce,
            Microwave,
            Mug,
            Pan,
            Pen,
            Pencil,
            Plate,
            Pot,
            Potato,
            SideTable,
            Sink,
            Sofa,
            SoapBottle,
            Spoon,
            SprayBottle,
            Statue,
            Toaster,
            Tomato,
            Vase,
            WashingMachine,
            WineBottle,
        )
        renamed: dict[str, type[HasRootBody]] = {
            RenamedProcthorType.ARM_CHAIR: Armchair,
            RenamedProcthorType.GARBAGE_CAN: TrashCan,
            RenamedProcthorType.CLOTHES_DRYER: TumbleDryer,
            RenamedProcthorType.BUTTER_KNIFE: Knife,
            RenamedProcthorType.SALT_SHAKER: SaltContainer,
            RenamedProcthorType.DISH_SPONGE: Sponge,
        }
        return {
            annotation_class.__name__: annotation_class
            for annotation_class in same_name
        } | renamed

    @classproperty
    @memoize
    def room_annotation_classes(
        cls,
    ) -> dict[str, type[Kitchen | Bedroom | LivingRoom | Bathroom]]:
        """
        The annotation of each kind of room a ProcTHOR house has.
        """
        return {
            room_class.__name__: room_class
            for room_class in (Kitchen, Bedroom, LivingRoom, Bathroom)
        }

    @classproperty
    @memoize
    def normalized_described_type_names(cls) -> dict[str, str]:
        """
        ProcTHOR type spellings replaced before naming described objects.
        """
        return {DescribedObjectType.BASKETBALL: NormalizedDescribedTypeName.BASKETBALL}

    def create_world(self) -> World:
        """
        :return: A world with the rooms of the house, each with a floor, and below the
            floors the furniture and objects the robot can act on.
        :raises UnknownProcthorType: If the house holds a type that has no mapping.
        """
        rooms = {
            room.room_number: room
            for room in (
                ProcthorRoomRecord.from_json(payload=payload)
                for payload in self.house[ProcthorJsonKey.ROOMS]
            )
        }
        records = [
            ProcthorObjectRecord.from_json(payload=payload)
            for payload in self.house[ProcthorJsonKey.OBJECTS]
        ]
        self.require_mapped_types(rooms=list(rooms.values()), records=records)
        root_body = Body(name=PrefixedName(self.name))
        world = World()
        with world.modify_world():
            world.add_body(root_body)
            floor_bodies = {
                number: self.add_room(world=world, room=room, root_body=root_body)
                for number, room in rooms.items()
            }
            for record in records:
                self.add_object(
                    world=world,
                    record=record,
                    parent_body=floor_bodies[record.room_number],
                    parent_pose=rooms[record.room_number].center,
                )
        return world

    def require_mapped_types(
        self, *, rooms: list[ProcthorRoomRecord], records: list[ProcthorObjectRecord]
    ) -> None:
        """
        Check the house before any of it is added to a world, since a world that raises
        in the middle of a modification is left half built.

        :param rooms: The rooms of the house.
        :param records: The top-level objects of the house.
        :raises UnknownProcthorType: If a room or an object the robot acts on has a type
            that has no mapping.
        """
        for room in rooms:
            if room.type_name not in self.room_annotation_classes:
                raise UnknownProcthorType(
                    type_name=room.type_name, entity_identifier=room.identifier
                )
        self.require_mapped_object_types(records=records)

    def require_mapped_object_types(
        self, *, records: Sequence[ProcthorObjectRecord]
    ) -> None:
        """
        :param records: Objects of the house, whose children are checked too.
        :raises UnknownProcthorType: If an object the robot acts on has a type that has
            no mapping.
        """
        for record in records:
            if record.type_name in NonInteractiveProcthorType:
                continue
            self.find_annotation_factory(record=record)
            self.require_mapped_object_types(records=record.children)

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
            world=world,
            name=f"{room.identifier}|floor",
            parent_body=root_body,
            parent_T_body=room.center.world_transform,
        )
        floor = Floor(root=floor_body)
        world.add_semantic_annotation(floor)
        world.add_semantic_annotation(
            self.room_annotation_classes[room.type_name](floor=floor)
        )
        return floor_body

    def add_object(
        self,
        *,
        world: World,
        record: ProcthorObjectRecord,
        parent_body: Body,
        parent_pose: UnityPose,
    ) -> None:
        """
        Add an object and the objects on it to a world, unless the robot never acts on
        its type.

        :param world: The world, which is being modified.
        :param record: The object to add, of a mapped type.
        :param parent_body: The body the object is attached to.
        :param parent_pose: Where that body stands in the house.
        """
        if record.type_name in NonInteractiveProcthorType:
            return
        body = self.add_body(
            world=world,
            name=record.identifier,
            parent_body=parent_body,
            parent_T_body=parent_pose.world_transform.inverse()
            @ record.pose.world_transform,
        )
        world.add_semantic_annotation(
            self.find_annotation_factory(record=record)(root=body)
        )
        for child in record.children:
            self.add_object(
                world=world, record=child, parent_body=body, parent_pose=record.pose
            )

    @staticmethod
    def add_body(
        *,
        world: World,
        name: str,
        parent_body: Body,
        parent_T_body: HomogeneousTransformationMatrix,
    ) -> Body:
        """
        Add a body to a world, fixed to another body.

        :param world: The world, which is being modified.
        :param name: The name of the new body.
        :param parent_body: The body the new body is fixed to.
        :param parent_T_body: The pose of the new body relative to the parent body.
        :return: The new body.
        """
        body = Body(name=PrefixedName(name))
        world.add_connection(
            FixedConnection.create_with_dofs(
                world=world,
                parent=parent_body,
                child=body,
                parent_T_connection_expression=parent_T_body,
            )
        )
        return body

    def find_annotation_factory(
        self, *, record: ProcthorObjectRecord
    ) -> Callable[..., HasRootBody]:
        """
        :param record: An object of the house.
        :return: What makes the annotation of the object's body from the body: the class
            that models the type, or a description in natural language of the type where
            nothing models it.
        :raises UnknownProcthorType: If the type has no mapping.
        """
        type_name = record.type_name
        if type_name in self.modeled_annotation_classes:
            return self.modeled_annotation_classes[type_name]
        holds_objects = type_name == DescribedObjectType.BOX and any(
            child.type_name not in NonInteractiveProcthorType
            for child in record.children
        )
        if holds_objects or type_name in DescribedFurnitureType:
            return partial(NaturalLanguageDescription, description=type_name)
        if type_name in DescribedObjectType:
            display_name = self.normalized_described_type_names.get(
                type_name, type_name
            )
            return partial(
                NaturalLanguageWithTypeDescription,
                description=display_name,
                type_description=display_name,
            )
        raise UnknownProcthorType(
            type_name=type_name, entity_identifier=record.identifier
        )
