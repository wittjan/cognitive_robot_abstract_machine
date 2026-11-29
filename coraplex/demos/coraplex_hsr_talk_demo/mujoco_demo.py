"""
The talk demo in MuJoCo: the HSR starts at the entry of the kitchen lab and a human
stands in the living room. The plan is the one the real robot runs.

Run it from this folder::

    python mujoco_demo.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from coraplex.plans.executors import PhysicallySimulatedPlanExecutor, PlanExecutor
from demo import TalkDemonstration
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.adapters.package_resolver import SearchPathFileResolver
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.semantic_annotations.semantic_annotations import Human
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection

# %% the human


class SceneFile(PathEnumeration):
    """
    The files the simulated scene adds, under the coraplex resources.
    """

    HUMAN = (
        Path(__file__).resolve().parents[2]
        / "resources"
        / "objects"
        / "human"
        / "human.urdf"
    )
    """
    The rigid human whose front is its x-axis, with its meshes beside it.
    """


# %% the demonstration


@dataclass(kw_only=True)
class MujocoTalkDemonstration(TalkDemonstration):
    """
    :class:`TalkDemonstration` in MuJoCo, with the person to find standing in the living
    room.
    """

    executor_type: type[PlanExecutor] = PhysicallySimulatedPlanExecutor
    """
    The executor that performs the plan in MuJoCo.
    """

    robot_start: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(x=0.4)
    )
    """
    Where the robot starts: just inside the door in the south wall of the kitchen lab,
    facing into the room.
    """

    world_T_human: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=1.6, y=2.8, yaw=-math.pi / 2
        )
    )
    """
    Where the human stands in the living room, facing the kitchen.
    """

    def robot_specification(self) -> RobotSpecification:
        """
        :return: The HSR at :attr:`robot_start`.
        """
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            odometry_T_robot_start=self.robot_start,
        )

    def build_simulated_world(self) -> World:
        """
        As :meth:`TalkDemonstration.build_simulated_world`, with the human standing at
        :attr:`world_T_human`.
        """
        world = super().build_simulated_world()
        human = URDFParser.from_file(
            str(SceneFile.HUMAN),
            path_resolver=SearchPathFileResolver(
                root_directories=[str(SceneFile.HUMAN.parent)]
            ),
        ).create_world()
        human_root = human.root
        world.merge_world(
            human,
            root_connection=FixedConnection(
                parent=world.root,
                child=human_root,
                parent_T_connection_expression=self.world_T_human,
            ),
        )
        with world.modify_world():
            world.add_semantic_annotation(Human(root=human_root))
        return world


# %% running it

if __name__ == "__main__":
    MujocoTalkDemonstration().run()
