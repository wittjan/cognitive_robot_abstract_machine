"""
Turns the steps of a plan of cramspeech's plan model into coraplex actions.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import cached_property, partial
from itertools import groupby

import numpy

from coraplex.datastructures.enums import DetectionTechnique
from coraplex.locations.locations import NavigableLocation, ReachabilityLocation
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.composite.carrying import CarryAction
from coraplex.robot_plans.actions.composite.facing import FaceAndLookAtAction
from coraplex.robot_plans.actions.composite.searching import (
    SearchRoomAction,
    SearchSurfaceAction,
)
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndOpenAction,
    MoveAndPickUpAction,
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.core.container import CloseAction
from coraplex.robot_plans.actions.core.misc import DetectAction
from coraplex.robot_plans.actions.core.navigation import (
    FaceAtAction,
    GetReadyToDriveAction,
    LookAtAction,
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.placing import ForwardReachingPlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from coraplex.robot_plans.actions.core.speech import TalkAction
from coraplex.robot_plans.task_definitions import Carry, Command, Step
from cramph.context import StatechartContext
from cramph.node import StatechartNode
from cramph.threaded_nodes import FunctionCall
from cramspeech.inference.world_reader import ReadWorld, WorldGraphReader
from cramspeech.piper import Speaker
from cramspeech.planning_core.plan_language import (
    CloseStep,
    CommandPlan,
    CountObjectsStep,
    FindObjectStep,
    GiveStep,
    NavigateToLocationStep,
    NavigateToPersonStep,
    ObjectSuperlative,
    OpenStep,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.planning_core.world import (
    HouseholdItemNode,
    ObjectNode,
    PlaceNode,
    WorldSnapshot,
)
from krrood.entity_query_language.factories import a, variable
from krrood.entity_query_language.verbalization.morphology import singular
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Point2,
    Pose,
    Pose2D,
)
from semantic_digital_twin.reasoning.queries import (
    find_free_standing_pose,
    sort_annotations_by_volume,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import (
    HasCounterTop,
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Door,
    Drawer,
    Floor,
    Human,
    Room,
)
from semantic_digital_twin.world import World


# %% what the names in a plan stand for


@dataclass(kw_only=True)
class NamedWorld:
    """
    Maps the identifiers used in plans to the rooms, furniture and objects of a world.
    """

    reader: WorldGraphReader
    """
    Reads the world.
    """

    read_world: ReadWorld
    """
    The rooms, furniture and objects that were read.
    """

    furniture_by_identifier: dict[str, HasRootBody]
    """
    The furniture each plan identifier stands for.
    """

    snapshot: WorldSnapshot
    """
    The world as the plan model sees it.
    """

    @property
    def world(self) -> World:
        """
        The underlying world read by :attr:`reader`.
        """
        return self.reader.world

    @classmethod
    def from_world(cls, *, world: World, world_identifier: str) -> NamedWorld:
        """
        Name furniture after its body, such as ``coffee_table_1``, so spoken names match
        the plan identifiers.

        :param world: The world plans are written for.
        :param world_identifier: The identifier of the world.
        :return: The named view over ``world``.
        """
        reader = WorldGraphReader(world=world)
        read_world = reader.read_world()
        snapshot = reader.read_snapshot(world_identifier=world_identifier)
        body_names = {
            place.identifier: furniture.root.name.name
            for furniture, place in read_world.furniture_places.items()
        }
        renamed_ids = {
            identifier: f"{body_name}_1" for identifier, body_name in body_names.items()
        }
        graph = snapshot.world_graph
        places = tuple(
            replace(
                place,
                identifier=renamed_ids[place.identifier],
                label=body_names[place.identifier].replace("_", " "),
                category_labels=(place.label, *place.category_labels),
            )
            if place.identifier in body_names
            else place
            for place in graph.places
        )
        objects = tuple(
            replace(
                item,
                place_identifier=renamed_ids.get(
                    item.place_identifier, item.place_identifier
                ),
            )
            for item in graph.objects
        )
        return cls(
            reader=reader,
            read_world=read_world,
            furniture_by_identifier={
                renamed_ids[place.identifier]: furniture
                for furniture, place in read_world.furniture_places.items()
            },
            snapshot=replace(
                snapshot,
                world_graph=replace(graph, places=places, objects=objects),
                open_containers=frozenset(
                    renamed_ids[container] for container in snapshot.open_containers
                ),
            ),
        )

    @cached_property
    def locations_by_identifier(self) -> dict[str, Room | HasRootBody]:
        """
        The room or furniture each plan identifier stands for; floor identifiers resolve
        to their room.
        """
        rooms = {
            identifier: room
            for room, floor in self.read_world.floors.items()
            for identifier in (floor.room_identifier, floor.identifier)
        }
        return rooms | self.furniture_by_identifier

    @cached_property
    def item_nodes(self) -> dict[IsGraspable, HouseholdItemNode]:
        """
        The graph node of each object, mapped to a held node while the robot holds it.
        """
        items = self.reader.objects
        held = [item for item in items if self.reader.is_held(item=item)]
        standing = [item for item in items if item not in held]
        graph = self.snapshot.world_graph
        return dict(zip(standing, graph.objects)) | dict(zip(held, graph.held_objects))

    @property
    def vocabulary(self) -> list[str]:
        """
        Deduplicated spoken words for objects, furniture and rooms, objects first.
        """
        graph = self.snapshot.world_graph
        words = (
            *(item.label for item in graph.objects),
            *(place.label for place in graph.places),
            *(room.kind for room in graph.rooms),
        )
        return list(dict.fromkeys(words))

    def find_room_identifier(self, *, item: HasRootBody) -> str:
        """
        :param item: An entity located in the world.
        :return: The identifier of the room holding ``item``.
        """
        return self.read_world.floors[self.reader.find_room(item=item)].room_identifier

    def get_room(self, *, identifier: str) -> Room:
        """
        :param identifier: A room or place identifier.
        :return: The room named by ``identifier`` or containing that place.
        """
        place = self.snapshot.world_graph.places_by_identifier.get(identifier)
        room_identifier = identifier if place is None else place.room_identifier
        return self.locations_by_identifier[room_identifier]

    def find_places(self, *, identifier: str) -> list[PlaceNode]:
        """
        :param identifier: A room or place identifier.
        :return: That place, or every place inside that room.
        """
        location = self.locations_by_identifier[identifier]
        graph = self.snapshot.world_graph
        if not isinstance(location, Room):
            return [graph.places_by_identifier[identifier]]
        room_identifier = self.read_world.floors[location].room_identifier
        return [
            place for place in graph.places if place.room_identifier == room_identifier
        ]

    def find_objects(
        self,
        *,
        words: str,
        location_identifier: str,
        superlative: ObjectSuperlative | None = None,
    ) -> list[IsGraspable]:
        """
        :param words: Spoken object name or category.
        :param location_identifier: Room or place identifier to search within.
        :param superlative: Optional size or weight ordering.
        :return: Matching objects at ``location_identifier``.
        """
        place_identifiers = {
            place.identifier
            for place in self.find_places(identifier=location_identifier)
        }
        target_name = singular(words.casefold())
        matches = [
            item
            for item, node in self.item_nodes.items()
            if isinstance(node, ObjectNode)
            and node.place_identifier in place_identifiers
            and target_name in node.names
        ]
        if superlative is None:
            return matches
        if superlative is ObjectSuperlative.THINNEST:
            return sorted(
                matches, key=lambda item: item.root.combined_mesh.extents.min()
            )
        return list(
            sort_annotations_by_volume(
                annotations=matches,
                order=superlative
                in (ObjectSuperlative.SMALLEST, ObjectSuperlative.LIGHTEST),
            ).evaluate()
        )

    def find_surfaces(self, *, identifier: str) -> list[HasSupportingSurface]:
        """
        :param identifier: The identifier of a place or a room.
        :return: Supporting surfaces of the place, or of the open furniture in the room.
        """
        is_room = isinstance(self.locations_by_identifier[identifier], Room)
        candidates = [
            (furniture.counter_top if isinstance(furniture, HasCounterTop) else None)
            or furniture
            for place in self.find_places(identifier=identifier)
            if place.identifier in self.furniture_by_identifier
            and (place.has_open_surface or not is_room)
            for furniture in (self.furniture_by_identifier[place.identifier],)
        ]
        return [
            surface
            for surface in candidates
            if isinstance(surface, HasSupportingSurface)
        ]

    def find_closures(
        self, *, identifier: str, only_open: bool = False
    ) -> list[Door | Drawer]:
        """
        :param identifier: The identifier of a place or a room.
        :param only_open: Whether to return only closures that currently stand open.
        :return: Movable doors, then drawers, of the place that have a handle.
        """
        closures = self.reader.furniture_closures.get(
            self.locations_by_identifier[identifier], []
        )
        return sorted(
            (
                closure
                for closure in closures
                if closure.handle is not None
                and closure.movable_joint is not None
                and (not only_open or self.reader.is_open(closure=closure))
            ),
            key=lambda closure: isinstance(closure, Drawer),
        )

    def is_closed(self, *, identifier: str) -> bool:
        """
        :param identifier: The identifier of a place or a room.
        :return: Whether the place has movable closures and none of them stands open.
        """
        closures = self.find_closures(identifier=identifier)
        return bool(closures) and not any(
            self.reader.is_open(closure=closure) for closure in closures
        )


# %% turning plan steps into actions


@dataclass(kw_only=True)
class StepMapper:
    """
    Turns the steps of one command into coraplex actions.

    .. warning:: Map a step only after the one before it was carried out.
    """

    named_world: NamedWorld
    """
    What the names in the plans stand for.
    """

    robot: AbstractRobot
    """
    The robot that carries out the plans.
    """

    operator: Human
    """
    The person who gives the instructions.
    """

    location_identifier: str
    """
    The room or place the last step was about.
    """

    operator_distance: float = 1.1
    """
    How far in front of the operator the robot stands, in meters.
    """

    waypoint_threshold: float = 0.04
    """
    How close the base gets to each waypoint of a drive, in meters and in radians,
    before it goes on to the next.
    """

    driving_clearance: float = 0.1
    """
    How far the base keeps from obstacles beyond its radius while it drives, in meters.
    """

    standing_clearance: float = 0.15
    """
    How far the base keeps from obstacles where it stops, more than it keeps driving.
    """

    edge_clearance: float = 0.04
    """
    How far what the robot puts down stays away from edges and other objects, in meters.
    """

    speaker: Speaker | None = None
    """
    Says the sentences out loud on this computer, ``None`` to only log them.
    """

    found_object: IsGraspable | None = None
    """
    The object the last search found.
    """

    result: str | None = None
    """
    What the last comparing search or count found out.
    """

    gave_up: bool = False
    """
    Whether the robot leaves out the rest of the command.
    """

    # %% what the robot can do

    @classproperty
    def supported_step_types(cls) -> frozenset[type[PlanStep]]:
        """
        The plan step classes this mapper translates into actions.
        """
        return frozenset(
            {
                NavigateToLocationStep,
                NavigateToPersonStep,
                FindObjectStep,
                PickUpStep,
                PlaceStep,
                OpenStep,
                CloseStep,
                GiveStep,
                CountObjectsStep,
                SayStep,
            }
        )

    def refresh(self, *, world: World, world_identifier: str) -> None:
        """
        Rebuild :attr:`named_world` from the current state of ``world``.

        :param world: The world to re-read.
        :param world_identifier: The identifier for the refreshed snapshot.
        """
        self.named_world = NamedWorld.from_world(
            world=world, world_identifier=world_identifier
        )

    def create_actions(
        self, *, step: PlanStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: A supported step that :meth:`find_refusal` has nothing against.
        :param context: The context the actions run in.
        :return: The actions that carry out ``step``, in order.
        """
        match step:
            case NavigateToLocationStep():
                return self.create_drive_to_location(step=step)
            case NavigateToPersonStep():
                return self.create_drive_to_operator()
            case FindObjectStep():
                return self.create_search(step=step, context=context)
            case PickUpStep():
                return self.create_pick_up(step=step, context=context)
            case PlaceStep():
                return self.create_placing(step=step, context=context)
            case OpenStep():
                return self.create_opening(step=step, context=context)
            case CloseStep():
                return self.create_closing(step=step, context=context)
            case GiveStep():
                return self.create_hand_over()
            case CountObjectsStep():
                return self.create_count(step=step)
            case SayStep():
                return self.create_talking(
                    sentence=self.create_sentence(text=step.text)
                )
            case _:
                return []

    def is_supported(self, *, step: PlanStep) -> bool:
        """
        :param step: A step of a plan.
        :return: Whether the robot can carry out this kind of step, limited to the
            operator for person steps.
        """
        if isinstance(step, (NavigateToPersonStep, GiveStep)):
            return step.person == PersonName.OPERATOR
        return type(step) in self.supported_step_types

    def find_refusal(self, *, step: PlanStep) -> SayToken | None:
        """
        :param step: A supported step.
        :return: What to say instead of carrying it out in the current world, or
            ``None`` if nothing speaks against it.
        """
        match step:
            case FindObjectStep():
                return self.find_search_refusal(step=step)
            case PickUpStep():
                item = self.choose_object(step=step)
                if item is None:
                    return SayToken.NOT_FOUND
                return None if self.held_object in (None, item) else SayToken.CANNOT_DO
            case OpenStep() | CloseStep():
                can_act = bool(
                    self.named_world.find_closures(identifier=step.location)
                ) and self.can_free_hand(identifier=step.location)
                return None if can_act else SayToken.CANNOT_DO
            case GiveStep():
                return SayToken.CANNOT_DO if self.held_object is None else None
            case PlaceStep():
                goal_pose = self.choose_placing_pose(location_identifier=step.location)
                can_place = goal_pose is not None and (
                    not self.has_to_open(step=step, goal_pose=goal_pose)
                    or self.can_free_hand(identifier=step.location)
                )
                return None if can_place else SayToken.CANNOT_DO
            case _:
                return None

    def find_search_refusal(self, *, step: FindObjectStep) -> SayToken | None:
        """
        :param step: A step searching for an object.
        :return: Refusal token if the object is absent or unreachable, else ``None``.
        """
        item = self.choose_object(step=step)
        if item is None:
            return SayToken.NOT_FOUND
        if item is self.held_object:
            return None
        node = self.named_world.item_nodes[item]
        if node.is_enclosed:
            can_open = not self.named_world.is_closed(
                identifier=node.place_identifier
            ) or self.can_free_hand(identifier=node.place_identifier)
            return None if can_open else SayToken.CANNOT_DO
        location = self.named_world.locations_by_identifier[self.location_identifier]
        if not isinstance(location, Room) and not self.named_world.find_surfaces(
            identifier=node.place_identifier
        ):
            return SayToken.CANNOT_DO
        return None

    # %% the rooms of a command

    def find_locations(self, *, command: CommandPlan) -> list[str]:
        """
        :param command: A command whose steps are all supported.
        :return: The room or place identifier each step is carried out at.
        """
        location = self.location_identifier
        locations = []
        for step in command.steps:
            match step:
                case NavigateToLocationStep() | PlaceStep() | OpenStep() | CloseStep():
                    location = step.location
                case NavigateToPersonStep() | GiveStep():
                    location = self.named_world.find_room_identifier(item=self.operator)
            locations.append(location)
        return locations

    def split_by_room(self, *, command: CommandPlan, instruction: str) -> Command:
        """
        :param command: A command whose steps are all supported.
        :param instruction: The instruction the command belongs to.
        :return: The command split into consecutive stays in each room.
        """
        rooms = [
            type(self.named_world.get_room(identifier=location))
            for location in self.find_locations(command=command)
        ]
        stays = [
            StayInRoom(
                rooms={room},
                plan_steps=[step for _, step in steps_in_room],
                mapper=self,
            )
            for room, steps_in_room in groupby(
                zip(rooms, command.steps), key=lambda step_in_room: step_in_room[0]
            )
        ]
        return Command(
            instruction=instruction,
            steps=stays,
            carries=StayInRoom.find_carries(stays=stays),
        )

    # %% driving

    def create_drive_to_location(
        self, *, step: NavigateToLocationStep
    ) -> list[StatechartNode]:
        """
        :param step: The step naming a room or a piece of furniture.
        :return: The drive to a free spot near its middle, facing it.
        """
        return self.create_drive(
            goal=find_free_standing_pose(
                robot=self.robot,
                goal=self.named_world.locations_by_identifier[step.location],
                margin=self.standing_clearance,
            ),
            goal_location_identifier=step.location,
        )

    def create_drive_to_operator(self) -> list[StatechartNode]:
        """
        :return: The drive to the front of the operator, facing them.
        """
        in_front_of_operator = (
            self.operator.root.global_pose.homogeneous_matrix
            @ HomogeneousTransformationMatrix.from_xyz_rpy(
                x=self.operator_distance, yaw=numpy.pi
            )
        )
        return self.create_drive(
            goal=Pose2D.from_pose(in_front_of_operator.pose),
            goal_location_identifier=self.named_world.find_room_identifier(
                item=self.operator
            ),
        )

    def create_drive(
        self, *, goal: Pose2D, goal_location_identifier: str
    ) -> list[StatechartNode]:
        """
        :param goal: Where the base drives to.
        :param goal_location_identifier: The room or place it arrives at.
        :return: The drive around obstacles with the arm parked low.
        """
        self.location_identifier = goal_location_identifier
        return [
            GetReadyToDriveAction(),
            self.create_parking(),
            PathPlanningNavigateAction(
                start=self.find_standing_pose(),
                planar_goal_pose=goal,
                obstacle_clearance=self.driving_clearance,
                threshold=self.waypoint_threshold,
            ),
        ]

    def find_standing_pose(self) -> Pose2D:
        """
        :return: The pose closest to the robot at which its base is clear of obstacles,
            keeping its current heading.
        """
        world = self.named_world.world
        robot_pose = self.robot.root.global_pose
        room = self.named_world.get_room(
            identifier=self.named_world.snapshot.robot_location
        )
        free_space = room.floor.navigable_space(
            robot=self.robot, margin=self.standing_clearance
        )
        point = free_space.nearest_free_point(point=Point2.from_pose(robot_pose))
        return Pose2D(world.transform(point, world.root), yaw=float(robot_pose.yaw))

    def create_parking(self) -> ParkArmsAction:
        """
        :return: A new action holding the arm close to the body.
        """
        return ParkArmsAction(arms=self.robot.all_arms)

    # %% looking

    def choose_object(self, *, step: FindObjectStep | PickUpStep) -> IsGraspable | None:
        """
        :param step: The step naming an object.
        :return: The matching held object or object at :attr:`location_identifier`, or
            ``None`` if there is none.
        """
        held = self.held_object
        if (
            held is not None
            and singular(step.item_name.casefold())
            in self.named_world.item_nodes[held].names
        ):
            return held
        matches = self.named_world.find_objects(
            words=step.item_name,
            location_identifier=self.location_identifier,
            superlative=step.superlative if isinstance(step, FindObjectStep) else None,
        )
        if isinstance(step, PickUpStep) and self.found_object in matches:
            return self.found_object
        return matches[0] if matches else None

    def create_search(
        self, *, step: FindObjectStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step naming the object.
        :param context: The context the actions run in.
        :return: The search of the place or room the robot is at.
        """
        item = self.choose_object(step=step)
        node = self.named_world.item_nodes[item]
        if step.superlative is not None:
            self.result = node.label
        self.found_object = item
        if item is self.held_object:
            return [self.create_parking()]
        if node.is_enclosed:
            return self.create_look_inside(item=item, context=context)
        actions = self.create_open_search(item=item)
        self.location_identifier = node.place_identifier
        return actions

    def create_open_search(self, *, item: IsGraspable) -> list[StatechartNode]:
        """
        :param item: An object standing openly in the current room or on a surface.
        :return: Parking, moving clear of obstacles, and searching the room or surface.
        """
        location = self.named_world.locations_by_identifier[self.location_identifier]
        search_action: StatechartNode
        if isinstance(location, Room):
            search_action = SearchRoomAction(
                object_type=type(item),
                room=location,
                detects_only_in_room=True,
                obstacle_clearance=self.driving_clearance,
            )
        else:
            place_identifier = self.named_world.item_nodes[item].place_identifier
            surfaces = self.named_world.find_surfaces(identifier=place_identifier)
            if not surfaces:
                return [self.create_parking()]
            room = self.named_world.get_room(identifier=place_identifier)
            search_action = SearchSurfaceAction(
                object_type=type(item),
                surface=surfaces[0],
                floors=[room.floor],
                detection_room=room,
                obstacle_clearance=self.driving_clearance,
            )
        return [
            self.create_parking(),
            NavigateAction(planar_goal_pose=self.find_standing_pose()),
            search_action,
        ]

    def create_look_inside(
        self, *, item: IsGraspable, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param item: An object inside furniture with doors or drawers.
        :param context: The context the actions run in.
        :return: Opening the furniture if closed, driving in front of it and looking at
            the object inside.
        """
        place_identifier = self.named_world.item_nodes[item].place_identifier
        item_pose = Pose(reference_frame=item.root)
        return [
            *self.create_opening(
                step=OpenStep(location=place_identifier), context=context
            ),
            *self.create_drive_to_location(
                step=NavigateToLocationStep(location=place_identifier)
            ),
            FaceAndLookAtAction(
                face_at=FaceAtAction(look_target=item_pose),
                look_at=LookAtAction(look_target=item_pose),
            ),
            DetectAction(
                technique=DetectionTechnique.TYPES,
                object_sem_annotation=type(item),
                accept_first_if_multiple=True,
            ),
        ]

    def create_count(self, *, step: CountObjectsStep) -> list[StatechartNode]:
        """
        Search the current room or surface for matching objects and store how many exist
        in :attr:`result`.

        :param step: The step naming the objects to count.
        :return: The room or surface search actions, or parking if none stand openly.
        """
        items = self.named_world.find_objects(
            words=step.item_name, location_identifier=self.location_identifier
        )
        self.result = str(len(items))
        open_item = next(
            (
                item
                for item in items
                if not self.named_world.item_nodes[item].is_enclosed
            ),
            None,
        )
        if open_item is None:
            return [self.create_parking()]
        return self.create_open_search(item=open_item)

    # %% handling objects

    @property
    def arm(self) -> Arm:
        """
        The arm the robot picks up with.
        """
        return self.robot.all_arms[0]

    @property
    def held_object(self) -> IsGraspable | None:
        """
        The object currently held by the robot, or ``None`` if its hand is empty.
        """
        reader = self.named_world.reader
        return next(
            (item for item in reader.objects if reader.is_held(item=item)), None
        )

    def create_pick_up(
        self, *, step: PickUpStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step naming the object.
        :param context: The context the actions run in.
        :return: The pick-up, or only parking the arm if the robot already holds it.
        """
        item = self.choose_object(step=step)
        if item is self.held_object:
            return [self.create_parking()]
        return self.create_taking(item=item, context=context)

    def create_taking(
        self, *, item: IsGraspable, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param item: The object to take into the hand.
        :param context: The context the actions run in.
        :return: The pick-up from a reachable pose followed by parking the arm.
        """
        return [
            MoveAndPickUpAction.from_graspable_by_closest_grasps(
                graspable=item,
                arm=self.arm,
                context=context,
                free_floor_clearance=self.driving_clearance,
            ),
            self.create_parking(),
        ]

    def create_placing(
        self, *, step: PlaceStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step naming where the held object goes.
        :param context: The context the actions run in.
        :return: The placing, opening the furniture first if it is closed.
        """
        goal_pose = self.choose_placing_pose(location_identifier=step.location)
        self.location_identifier = step.location
        opening = (
            self.create_opening(step=OpenStep(location=step.location), context=context)
            if self.has_to_open(step=step, goal_pose=goal_pose)
            else []
        )
        return [
            *opening,
            *self.create_putting_down(goal_pose=goal_pose, context=context),
        ]

    def has_to_open(self, *, step: PlaceStep, goal_pose: Pose | None = None) -> bool:
        """
        :param step: A step naming a place the held object fits.
        :param goal_pose: Optional precomputed placing pose at ``step.location``.
        :return: Whether the target pose lies below the furniture's top while closed.
        """
        if not self.named_world.is_closed(identifier=step.location):
            return False
        furniture = self.named_world.locations_by_identifier[step.location]
        box = furniture.as_bounding_box_collection_in_frame(
            self.named_world.world.root
        ).bounding_box()
        target_pose = (
            goal_pose
            if goal_pose is not None
            else self.choose_placing_pose(location_identifier=step.location)
        )
        return float(target_pose.z) < box.max_z

    def create_putting_down(
        self, *, goal_pose: Pose, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param goal_pose: Where the held object goes.
        :param context: The context the actions run in.
        :return: The placing from a reachable pose followed by parking the arm.
        """
        standing_position = variable(
            Pose2D,
            domain=NavigableLocation(
                location=ReachabilityLocation(
                    target_pose=goal_pose, arm=self.arm, context=context
                ),
                context=context,
                floors=context.world.get_semantic_annotations_by_type(Floor),
                obstacle_clearance=self.driving_clearance,
            ),
        )
        return [
            a(MoveAndPlaceAction)(
                carry=a(CarryAction)(
                    navigate=a(NavigateAction)(planar_goal_pose=standing_position),
                    holding_arms=[],
                ),
                face_and_look_at=a(FaceAndLookAtAction)(
                    face_at=a(FaceAtAction)(look_target=goal_pose),
                    look_at=a(LookAtAction)(look_target=goal_pose),
                ),
                place=a(ForwardReachingPlaceAction)(
                    arm=self.arm, graspable=self.held_object, goal_pose=goal_pose
                ),
            ),
            self.create_parking(),
        ]

    def create_hand_over(self) -> list[StatechartNode]:
        """
        :return: The drive to the operator and announcing the object; the robot keeps
            holding it because the simulated operator cannot take it.
        """
        label = self.named_world.item_nodes[self.held_object].label
        return [
            *self.create_drive_to_operator(),
            *self.create_talking(sentence=f"Here is the {label}."),
        ]

    def choose_placing_pose(self, *, location_identifier: str) -> Pose | None:
        """
        :param location_identifier: The room or place to put the held object down in.
        :return: The free spot there closest to the robot, or ``None`` if none fits or
            the hand is empty.
        """
        if self.held_object is None:
            return None
        close_to = Point2.from_pose(self.robot.root.global_pose)
        poses = [
            self.find_free_pose(surface=surface, close_to=close_to)
            for surface in self.named_world.find_surfaces(
                identifier=location_identifier
            )
        ]
        return min(
            (pose for pose in poses if pose is not None),
            key=lambda pose: numpy.hypot(
                float(pose.x - close_to.x), float(pose.y - close_to.y)
            ),
            default=None,
        )

    def find_free_pose(
        self, *, surface: HasSupportingSurface, close_to: Point2
    ) -> Pose | None:
        """
        :param surface: The surface to put the held object down on.
        :param close_to: Reference point in the world root frame.
        :return: Upright placing pose on ``surface``, or ``None`` if the object does not
            fit.
        """
        world = self.named_world.world
        mesh = self.held_object.root.combined_mesh
        radius = float(mesh.extents[:2].max()) / 2 + self.edge_clearance
        free_space = surface.planar_free_space(
            max_height=float(mesh.extents[2]), bloat_obstacles=radius
        )
        if free_space.graph.num_nodes() == 0:
            return None
        box = free_space.search_space.bounding_box()
        min_x, max_x = box.min_x + radius, box.max_x - radius
        min_y, max_y = box.min_y + radius, box.max_y - radius
        wished = world.transform(close_to, surface.supporting_surface)
        spot = free_space.nearest_free_point(
            point=Point2(
                x=numpy.clip(float(wished.x), min_x, max_x),
                y=numpy.clip(float(wished.y), min_y, max_y),
                reference_frame=surface.supporting_surface,
            )
        )
        if not (min_x <= float(spot.x) <= max_x and min_y <= float(spot.y) <= max_y):
            return None
        position = world.transform(spot, world.root)
        top = float(surface.supporting_surface.global_pose.z)
        return Pose.from_xyz_rpy(
            x=float(position.x),
            y=float(position.y),
            z=top - float(mesh.bounds[0][2]),
            reference_frame=world.root,
        )

    # %% opening and closing

    def create_opening(
        self, *, step: OpenStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step naming the furniture.
        :param context: The context the actions run in.
        :return: Opening its first door or drawer, or only parking if already open.
        """
        self.location_identifier = step.location
        if not self.named_world.is_closed(identifier=step.location):
            return [self.create_parking()]
        [closure, *_] = self.named_world.find_closures(identifier=step.location)
        return self.create_with_free_hand(
            actions=[
                MoveAndOpenAction.from_handle_by_closest_grasps(
                    handle=closure.handle, arm=self.arm, context=context
                ),
                self.create_parking(),
            ],
            identifier=step.location,
            context=context,
        )

    def create_closing(
        self, *, step: CloseStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step naming the furniture.
        :param context: The context the actions run in.
        :return: Closing every open door and drawer, or only parking if none is open.
        """
        self.location_identifier = step.location
        open_closures = self.named_world.find_closures(
            identifier=step.location, only_open=True
        )
        if not open_closures:
            return [self.create_parking()]
        return self.create_with_free_hand(
            actions=[
                *self.create_drive_to_location(
                    step=NavigateToLocationStep(location=step.location)
                ),
                *(
                    action
                    for closure in open_closures
                    for action in (
                        CloseAction.from_handle(handle=closure.handle, arm=self.arm),
                        self.create_parking(),
                    )
                ),
            ],
            identifier=step.location,
            context=context,
        )

    def choose_pose_aside(self, *, identifier: str) -> Pose | None:
        """
        :param identifier: A piece of furniture.
        :return: A placing pose on open furniture in the same room, or ``None`` if none
            fits or the hand is empty.
        """
        place = self.named_world.snapshot.world_graph.places_by_identifier[identifier]
        return self.choose_placing_pose(location_identifier=place.room_identifier)

    def can_free_hand(self, *, identifier: str) -> bool:
        """
        :param identifier: The furniture the hand is needed for.
        :return: Whether the hand is empty or the held object can be put aside nearby.
        """
        return (
            self.held_object is None
            or self.choose_pose_aside(identifier=identifier) is not None
        )

    def create_with_free_hand(
        self,
        *,
        actions: list[StatechartNode],
        identifier: str,
        context: StatechartContext,
    ) -> list[StatechartNode]:
        """
        :param actions: Actions that require an empty hand.
        :param identifier: The furniture they act on.
        :param context: The context the actions run in.
        :return: ``actions``, bracketing them with putting down and re-grasping any held
            object.
        """
        held = self.held_object
        if held is None:
            return actions
        goal_pose = self.choose_pose_aside(identifier=identifier)
        return [
            *self.create_putting_down(goal_pose=goal_pose, context=context),
            *actions,
            *self.create_taking(item=held, context=context),
        ]

    # %% speaking

    def create_talking(self, *, sentence: str) -> list[StatechartNode]:
        """
        :param sentence: The sentence the robot speaks.
        :return: Logging ``sentence``, followed by :attr:`speaker` saying it if set.
        """
        talking = TalkAction(sentence=sentence)
        if self.speaker is None:
            return [talking]
        return [
            talking,
            FunctionCall(function=partial(self.speaker.say, text=sentence)),
        ]

    def create_sentence(self, *, text: SayToken | str) -> str:
        """
        :param text: The token or literal sentence from a :class:`SayStep`.
        :return: The spoken English sentence.
        """
        now = datetime.now()
        tomorrow = now + timedelta(days=1)
        sentences: dict[SayToken, str] = {
            SayToken.RESULT: (
                "I have no result to report."
                if self.result is None
                else f"The answer is: {self.result}."
            ),
            SayToken.GREETING: "Hello, I am Toya.",
            SayToken.TIME: f"It is {now:%H:%M}.",
            SayToken.TODAY: f"Today is {now:%A, %B} {now.day}.",
            SayToken.TOMORROW: f"Tomorrow is {tomorrow:%A, %B} {tomorrow.day}.",
            SayToken.ABOUT_MYSELF: (
                "I am Toya, the household robot of team SUTURO from the University "
                "of Bremen."
            ),
            SayToken.TEAM_NAME: "My team is called SUTURO.",
            SayToken.TEAM_COUNTRY: "My team is from Germany.",
            SayToken.TEAM_AFFILIATION: "My team is from the University of Bremen.",
            SayToken.WEEKDAY: f"Today is {now:%A}.",
            SayToken.DAY_OF_MONTH: f"Today is day {now.day} of the month.",
            SayToken.NOT_FOUND: "I am sorry, I could not find that.",
            SayToken.CANNOT_DO: "I am sorry, I cannot do that.",
        }
        return sentences.get(text, text)


# %% ordering the steps by room


@dataclass(kw_only=True, eq=False)
class StayInRoom(Step):
    """
    Consecutive steps of one command that the robot carries out in the same room.
    """

    actions: list[Action] = field(default_factory=list)
    """
    Empty, since :attr:`mapper` creates the actions once the robot gets to them.
    """

    plan_steps: list[PlanStep]
    """
    The steps in the order the robot carries them out.
    """

    mapper: StepMapper
    """
    Turns the steps of the command into actions.
    """

    @staticmethod
    def find_carries(*, stays: list[StayInRoom]) -> list[Carry]:
        """
        :param stays: The stays of one command, in order.
        :return: Carry spans from pick-up stay to put-down stay, or to the last stay if
            never put down.
        """
        carries = []
        picked_up_in = None
        for stay in stays:
            for step in stay.plan_steps:
                match step:
                    case PickUpStep():
                        picked_up_in = stay
                    case PlaceStep() if picked_up_in is not None:
                        carries.append(Carry(pick_up=picked_up_in, put_down=stay))
                        picked_up_in = None
        if picked_up_in is not None:
            carries.append(Carry(pick_up=picked_up_in, put_down=stays[-1]))
        return carries
