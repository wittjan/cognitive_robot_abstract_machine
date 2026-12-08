"""
Tracy's two arms hand an avocado over in the air, without laying it down, in MuJoCo.

Run it with a MuJoCo viewer, from inside this folder::

    python demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# The demos share the modules of the folder above.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from dataclasses import dataclass

import numpy as np

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.core.pick_up import (
    FixateObjectAction,
    GraspingAction,
    PickUpAction,
)
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
    SetGripperAction,
)
from coraplex.robot_plans.mixins import HasGraspApproach
from cramph.composites import Parallel, Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from scene import AvocadoDemonstration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Avocado

# %% the demonstration


@dataclass(kw_only=True)
class AvocadoInAirHandoverDemonstration(AvocadoDemonstration):
    """
    The left arm holds the avocado up between the arms by its base, and the right arm
    takes it out of the left hand from the opposite side.
    """

    ros_node_name: str = "avocado_in_air_handover_demo"
    """
    The name of the demonstration's ROS node.
    """

    giving_grasp_distance: float = 0.02
    """
    How far from the avocado's base the left hand holds it, in meters.
    """

    grasp_separation: float = 0.035
    """
    How much closer to the stem the right hand holds the avocado, in meters, which has
    to be more than the width of a finger.
    """

    handover_height: float = 0.3
    """
    How high above the table the avocado is handed over, in meters.
    """

    withdrawal_distance: float = 0.15
    """
    How far the left hand moves back once it let go, in meters.
    """

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Pick the avocado up with the left arm, let the right arm take it in the air, and
        lay it down on the right arm's side.
        """
        tracy = context.require_extension(extension_type=RobotAccess).robot
        [avocado] = context.world.get_semantic_annotations_by_type(
            semantic_annotation_type=Avocado
        )
        giving_arm, taking_arm = tracy.left_arm, tracy.right_arm
        giving_hand, taking_hand = giving_arm.end_effector, taking_arm.end_effector
        giving_grasp = self.grasp_from_above(
            avocado=avocado, distance_from_base=self.giving_grasp_distance
        )
        handover_pose = self.handover_pose(tracy=tracy)
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    PickUpAction(grasp_candidate=giving_grasp, arm=giving_arm),
                    MoveManipulatorAction(
                        arm=giving_arm,
                        goal_pose=giving_hand.tool_frame_goal_for_grasp(
                            grasp_pose=handover_pose
                        ),
                    ),
                    Parallel(
                        nodes=[
                            FixateObjectAction(end_effector=giving_hand),
                            GraspingAction(
                                grasp_candidate=self.opposite_grasp(grasp=giving_grasp),
                                arm=taking_arm,
                            ),
                        ]
                    ),
                    Parallel(
                        nodes=[
                            FixateObjectAction(end_effector=taking_hand),
                            Sequence(
                                nodes=[
                                    SetGripperAction(
                                        gripper_configuration=giving_hand.default_configuration(
                                            state_type=GripperState.OPEN
                                        )
                                    ),
                                    MoveManipulatorAction(
                                        arm=giving_arm,
                                        goal_pose=HasGraspApproach.pre_grasp_pose(
                                            reference_T_grasp=handover_pose,
                                            end_effector=giving_hand,
                                            distance=self.withdrawal_distance,
                                        ),
                                    ),
                                    ParkArmsAction(arms=[giving_arm]),
                                ]
                            ),
                        ]
                    ),
                    PlaceAction(
                        arm=taking_arm,
                        graspable=avocado,
                        goal_pose=self.rolled_over(
                            pose=self.resting_pose_at(
                                avocado=avocado, y=-self.side_distance
                            )
                        ),
                    ),
                    ParkArmsAction(arms=[taking_arm]),
                ]
            )
        )
        return statechart

    def handover_pose(self, *, tracy: Tracy) -> Pose3Dimensional:
        """
        :param tracy: The robot.
        :return: Where the left hand's grasp is during the handover: between the arms,
            pointing at the right arm, the avocado's stem away from Tracy.
        """
        return Pose3Dimensional.from_xyz_rpy(
            x=self.avocado_x,
            z=tracy.table.top_z + self.handover_height,
            roll=-np.pi / 2,
            yaw=-np.pi / 2,
            reference_frame=tracy._world.root,
        )

    def opposite_grasp(self, *, grasp: GraspCandidate) -> GraspCandidate:
        """
        :param grasp: A grasp across the avocado's long axis.
        :return: The grasp from the opposite side, :attr:`grasp_separation` closer to the
            stem.
        """
        grasp_T_opposite = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=self.grasp_separation, yaw=np.pi
        )
        return GraspCandidate(
            graspable=grasp.graspable,
            grasp_pose=(
                grasp.grasp_pose.to_coordinate_change() @ grasp_T_opposite
            ).pose,
        )

    @staticmethod
    def rolled_over(*, pose: Pose3Dimensional) -> Pose3Dimensional:
        """
        :param pose: A pose of the avocado.
        :return: The pose rolled half a turn about the avocado's long axis, so what
            pointed down points up.
        """
        return (
            pose.to_coordinate_change()
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(yaw=np.pi)
        ).pose


if __name__ == "__main__":
    AvocadoInAirHandoverDemonstration().run()
