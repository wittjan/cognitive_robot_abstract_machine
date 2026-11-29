"""
The real HSR finds its way into the living room of the kitchen lab, looks around the
room until it sees a person, drives up to them and says a few sentences out loud.

Needs the robot's ROS workspace sourced, for ``tmc_voice_msgs``, and a RoboKudo pipeline
answering queries for humans with their positions. Run it from this folder::

    python demo.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from typing_extensions import Iterator

from coraplex.demonstrations import RobotDemonstration
from coraplex.locations.base import Location
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PlanExecutor, RealRobotPlanExecutor
from coraplex.robot_plans.actions.core.misc import DetectHumansAction
from coraplex.robot_plans.actions.core.navigation import (
    LookAtAction,
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from coraplex.robot_plans.actions.core.speech import TalkAction
from cramph.composites import Sequence, TryInOrder
from cramph.context import ContextExtension, StatechartContext
from cramph.statechart import Statechart
from krrood.entity_query_language.factories import a, variable
from krrood.patterns.called_positionally import called_positionally
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Pose,
    Pose2D,
    RotationMatrix,
    Vector3,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import (
    KitchenEnvironment,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Floor,
    Human,
    Room,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox

# %% the scene


class RoomName(StrEnum):
    """
    The names of the rooms of the kitchen lab the demonstration searches.
    """

    LIVING_ROOM = "living_room"
    """The living room, west of the kitchen."""


# %% entering the room


@dataclass(eq=False, repr=False, kw_only=True)
class EnterRoomAction(PathPlanningNavigateAction):
    """
    Drives along the path :class:`PathPlanningNavigateAction` plans to
    :attr:`planar_goal_pose`, which has to lie in :attr:`room`, only as far as the first
    waypoint on the room's floor, facing along the rest of the path into the room.
    """

    room: Room
    """
    The room to enter.
    """

    def _path(self) -> list[Pose2D]:
        """
        :return: The poses of :meth:`PathPlanningNavigateAction._path` up to the first
            one on the floor of :attr:`room`.
        """
        path = super()._path()
        in_room = [
            index
            for index, pose in enumerate(path)
            if self._footprint_contains(
                floor=self.room.floor,
                position=self.world.transform(pose.position, self.world.root),
            )
        ]
        return path[: in_room[0] + 1]


# %% where to talk from


@dataclass(kw_only=True)
class InFrontOfNearestHuman(Location):
    """
    The place :attr:`talking_distance` in front of the human nearest to :attr:`robot`,
    on the line from the human to the robot and facing the human.

    It holds no place while the world holds no human.
    """

    robot: AbstractRobot
    """
    The robot that talks.
    """

    talking_distance: float = 1.0
    """
    How far from the human the robot's base stops, in meters.
    """

    def candidates(self) -> Iterator[Pose2D]:
        world = self.robot._world
        humans = world.get_semantic_annotations_by_type(Human)
        if not humans:
            return
        robot_position = self.robot.root.global_transform.position
        human_position = min(
            (human.root.global_transform.position for human in humans),
            key=lambda position: float(position.euclidean_distance(robot_position)),
        )
        towards_robot = robot_position - human_position
        towards_robot.scale(self.talking_distance)
        yield Pose2D.from_pose(
            HomogeneousTransformationMatrix.from_point_rotation_matrix(
                point=human_position + towards_robot,
                rotation_matrix=RotationMatrix.from_vectors(
                    x=-towards_robot, z=Vector3.Z()
                ),
                reference_frame=world.root,
            ).pose
        )


# %% the demonstration


@dataclass(kw_only=True)
class TalkDemonstration(RobotDemonstration):
    """
    The HSR parks its arm, finds its way into :attr:`searched_room`, looks around the
    room until it sees a person, drives up to them until it faces them
    from :attr:`InFrontOfNearestHuman.talking_distance` away, and says each of
    :attr:`sentences` in turn.
    """

    used_robot: type[AbstractRobot] = HSRB
    """
    The robot that talks.
    """

    ros_node_name: str = "hsr_talk_demo"
    """
    The name of the ROS node the demonstration runs as.
    """

    executor_type: type[PlanExecutor] = RealRobotPlanExecutor
    """
    The executor that performs the plan on the real robot.
    """

    searched_room: RoomName = RoomName.LIVING_ROOM
    """
    The room the person is searched in.
    """

    sentences: list[str] = field(
        default_factory=lambda: [
            "Hello, I am Toya.",
            "I found you in the living room.",
        ]
    )
    """
    The English sentences the robot says, in order.
    """

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=KitchenEnvironment())

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(self.used_robot)

    @called_positionally
    def is_scene_populated(self, world: World) -> bool:
        """
        :return: Whether the kitchen lab is in the world.
        """
        return bool(world.get_semantic_annotations_by_type(Floor))

    @called_positionally
    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        return [
            RobotAccess(
                robot=world.get_semantic_annotations_by_type(self.used_robot)[0]
            )
        ]

    @called_positionally
    def build_statechart(self, context: StatechartContext) -> Statechart:
        """
        Park the arm, drive along the path planned to the middle of
        :attr:`searched_room` until it enters the room, look towards the room's south,
        west and north until someone is seen, then drive up to the person and say each of
        :attr:`sentences` in turn.
        """
        world = context.world
        robot = context.require_extension(extension_type=RobotAccess).robot
        [room] = [
            room
            for room in world.get_semantic_annotations_by_type(Room)
            if room.name.name == self.searched_room
        ]
        floor_box = room.floor.root.collision.as_bounding_box_collection_in_frame(
            world.root
        ).bounding_box()
        camera_height = float(
            robot.get_default_camera().root.global_transform.position.z
        )
        middle_x = (floor_box.min_x + floor_box.max_x) / 2
        middle_y = (floor_box.min_y + floor_box.max_y) / 2
        sixth_of_width = (floor_box.max_x - floor_box.min_x) / 6
        sixth_of_depth = (floor_box.max_y - floor_box.min_y) / 6
        look_targets = [
            Pose.from_xyz_rpy(x, y, camera_height, reference_frame=world.root)
            for x, y in (
                (floor_box.min_x + sixth_of_width, middle_y),
                (middle_x, floor_box.max_y - sixth_of_depth),
                (floor_box.max_x - sixth_of_width, middle_y),
            )
        ]
        room_region = VolumetricBoundingBox(
            origin=HomogeneousTransformationMatrix(reference_frame=world.root),
            min_x=floor_box.min_x,
            min_y=floor_box.min_y,
            min_z=0.0,
            max_x=floor_box.max_x,
            max_y=floor_box.max_y,
            max_z=camera_height,
        )
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=robot.all_arms),
                    EnterRoomAction(
                        room=room,
                        planar_goal_pose=Pose2D.from_xy_yaw(
                            x=middle_x, y=middle_y, reference_frame=world.root
                        ),
                    ),
                    TryInOrder(
                        nodes=[
                            Sequence(
                                nodes=[
                                    LookAtAction(look_target=look_target),
                                    DetectHumansAction(region=room_region),
                                ]
                            )
                            for look_target in look_targets
                        ]
                    ),
                    a(NavigateAction)(
                        planar_goal_pose=variable(
                            Pose2D,
                            domain=InFrontOfNearestHuman(robot=robot),
                        )
                    ),
                    *[TalkAction(sentence=sentence) for sentence in self.sentences],
                ]
            )
        )
        return statechart


def main() -> World:
    """
    Run the demonstration on the real robot.

    :return: The world after the run, holding the person that was found.
    """
    return TalkDemonstration().run()


# %% running it

if __name__ == "__main__":
    main()
