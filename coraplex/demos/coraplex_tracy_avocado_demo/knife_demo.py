"""
Tracy's left arm holds an avocado while the right arm cuts parts off it with a knife.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property

import mujoco
import numpy as np

from coraplex.datastructures.enums import CuttingTechnique
from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.composite.tool_based import CuttingAction
from coraplex.robot_plans.actions.core.pick_up import (
    FixateObjectAction,
    GraspingAction,
)
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
    SetGripperAction,
)
from coraplex.robot_plans.mixins import HasGraspApproach
from coraplex.testing import attach_tool
from cramph.composites import Parallel, Sequence
from cramph.context import StatechartContext
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from cutting import CutThrough
from scene import AvocadoDemonstration, SceneFile
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from krrood_image.color import Color
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.adapters.multi_sim import (
    ContactCategories,
    GravityCompensation,
    MujocoGeom,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.qualities.quality import (
    Ripeness,
    RipenessStage,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Avocado,
    CuttingKnife,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% cutting what a hand holds


@dataclass(eq=False, repr=False, kw_only=True)
class HeldObjectCuttingAction(CuttingAction):
    """
    Cuts an object where it is when the cut starts, after the hand that holds it may
    have moved it.
    """

    look_ahead_distance: float = 0.002
    """
    How far ahead on its path the knife is pulled, in meters, which is also how far it
    overshoots where the path turns back up.
    """

    @cached_property
    def _waypoints(self) -> list[Point3Dimensional]:
        """
        :return: The waypoints of :attr:`CuttingAction._waypoints`, in the frame of the
            object.
        """
        return [
            self.world.transform(
                spatial_object=waypoint, target_frame=self.object_to_cut
            )
            for waypoint in super()._waypoints
        ]

    def create_steps(self) -> list[StatechartNode]:
        """
        :return: The nodes of :meth:`CuttingAction.create_steps`, following the path by
            :attr:`look_ahead_distance`.
        """
        trajectory, *alignments = super().create_steps()
        trajectory.look_ahead_distance = self.look_ahead_distance
        return [trajectory, *alignments]


# %% where to cut


@dataclass(kw_only=True)
class CuttingPlane:
    """
    A plane the knife is led through, and how the avocado is held for it.
    """

    center: np.ndarray
    """
    The middle of the stroke, in the avocado's frame.
    """

    pitch: float
    """
    The angle from the avocado's long axis to the direction the knife comes from, about
    the avocado's y axis, in radians.
    """

    stroke_length: float
    """
    How far the edge moves through the avocado, in meters.
    """

    turn: float = 0.0
    """
    How far the avocado is turned about its long axis for this cut, in radians.
    """


# %% the demonstration


@dataclass(kw_only=True)
class AvocadoKnifeDemonstration(AvocadoDemonstration, ABC):
    """
    The left arm holds the avocado by its base, the right arm cuts along every one of
    :meth:`cutting_planes` with a knife fixed to its gripper, and the left arm lifts what
    it still holds.

    .. note:: The avocado is split where the blade is once it is through. The knife
        collides with nothing, and meets the force of :class:`BladeResistance` instead.
    """

    ripeness_stage: RipenessStage = RipenessStage.RIPE
    """
    The stage of ripening the avocado is in, which sets how hard it is to cut.
    """

    side_distance: float = 0.0
    """
    How far to the left of Tracy's middle the avocado lies, in meters, where both arms
    reach it.
    """

    holding_distance: float = 0.025
    """
    How far from the avocado's base the left hand holds it, in meters.
    """

    cutting_height: float = 0.0
    """
    How high above the table the avocado is held for the cuts, in meters.
    """

    lifting_height: float = 0.15
    """
    How high the left hand lifts the rest of the avocado, in meters.
    """

    cut_through_type: type[CutThrough] = CutThrough
    """
    What happens to the avocado where the knife goes through it.
    """

    final_turn: float = 0.0
    """
    How far the rest of the avocado is turned about its long axis in the end, in radians.
    """

    @abstractmethod
    def cutting_planes(self, *, avocado: Avocado) -> list[CuttingPlane]:
        """
        :param avocado: The whole avocado.
        :return: Where it is cut, in this order, all at the same pitch.
        """

    @staticmethod
    def radius(*, avocado: Avocado, distance: float) -> float:
        """
        :param avocado: The whole avocado.
        :param distance: A distance from its base along its long axis, in meters.
        :return: How thick the avocado is there, from its long axis to its skin.
        """
        vertices = avocado.root.visual[0].mesh.vertices
        is_near = np.abs(vertices[:, 2] - distance) < 0.002
        return float(np.abs(vertices[is_near, 0]).max())

    def populate_scene(self, *, world: World) -> None:
        """
        Extends :meth:`AvocadoDemonstration.populate_scene` by the ripeness of the
        avocado.
        """
        super().populate_scene(world=world)
        [avocado] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Avocado
        )
        avocado.ripeness = Ripeness.from_stage(stage=self.ripeness_stage)

    def build_simulated_world(self) -> World:
        """
        Differs from :meth:`AvocadoDemonstration.build_simulated_world` in fixing a knife
        to the right gripper and adding, for every cut, a frame marking where to cut and
        the body that will be cut off.
        """
        world = super().build_simulated_world()
        [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
        [avocado] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Avocado
        )
        planes = self.cutting_planes(avocado=avocado)
        knife_world = STLParser(
            file_path="package://iai_objects/objects/big-knife.stl"
        ).create_world()
        with knife_world.modify_world():
            knife_world.root.collision = ShapeCollection()
        # Mounted at the pitch of the cuts, the knife cuts while the gripper points down.
        knife = attach_tool(
            world,
            tracy.right_arm,
            knife_world,
            {
                "y": -0.1,
                "z": 0.01,
                "roll": planes[0].pitch - np.pi / 2,
                "yaw": -np.pi / 2,
            },
        )
        with world.modify_world():
            world.add_semantic_annotations(
                semantic_annotations=[CuttingKnife(root=knife)]
            )
            for index, plane in enumerate(planes):
                world.add_connection(
                    connection=self.cutting_guide(
                        avocado=avocado, plane=plane, name=f"cutting_guide_{index}"
                    )
                )
                world.add_connection(
                    connection=Connection6DoF.create_with_dofs(
                        world=world,
                        parent=world.root,
                        child=self.weightless_frame(name=f"avocado_slice_{index}"),
                    )
                )
        return world

    @staticmethod
    def weightless_frame(*, name: str) -> Body:
        """
        :param name: The name of the body.
        :return: A body without a shape that gravity does not pull down.
        """
        body = Body(name=PrefixedName(name=name))
        body.add_simulator_property(
            simulator_property=GravityCompensation(fraction=1.0)
        )
        return body

    @staticmethod
    def cutting_guide(
        *, avocado: Avocado, plane: CuttingPlane, name: str
    ) -> FixedConnection:
        """
        :param avocado: The avocado.
        :param plane: Where to cut it.
        :param name: The name of the guide.
        :return: The connection fixing an invisible box to the avocado that a single cut
            of :class:`CuttingAction`, 10 mm before the end of the box, goes through at
            the origin of the box's body.
        """
        guide = Body(name=PrefixedName(name=name), inertial=Inertial.negligible())
        box = Box(
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=-0.03, reference_frame=guide
            ),
            scale=Scale(x=0.08, y=0.04, z=plane.stroke_length),
            color=Color.from_red_green_blue(red=0.0, green=0.0, blue=0.0, opacity=0.0),
        )
        box.add_simulator_property(
            simulator_property=MujocoGeom(
                contact_type=ContactCategories.NONE,
                contact_affinity=ContactCategories.NONE,
            )
        )
        guide.visual = guide.collision = ShapeCollection(
            shapes=[box], reference_frame=guide
        )
        x, y, z = plane.center
        turned = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            yaw=plane.turn, reference_frame=avocado.root
        ).to_np()
        tilted = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x, y=y, z=z, pitch=plane.pitch
        ).to_np()
        return FixedConnection(
            parent=avocado.root,
            child=guide,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional(
                turned @ tilted, reference_frame=avocado.root
            ),
        )

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Hold the avocado, make every cut, and lift the rest of it.
        """
        world = context.world
        tracy = context.require_extension(extension_type=RobotAccess).robot
        [avocado] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Avocado
        )
        holding_arm, cutting_arm = tracy.left_arm, tracy.right_arm
        holding_hand, cutting_hand = holding_arm.end_effector, cutting_arm.end_effector
        grasp = self.grasp_from_above(
            avocado=avocado, distance_from_base=self.holding_distance
        )
        world_T_hand = HasGraspApproach.pre_grasp_pose(
            reference_T_grasp=world.transform(
                spatial_object=grasp.grasp_pose, target_frame=world.root
            ),
            end_effector=holding_hand,
            distance=0.0,
        )
        steps = [
            SetGripperAction(
                gripper_configuration=cutting_hand.default_configuration(
                    state_type=GripperState.CLOSE
                )
            ),
            GraspingAction(grasp_candidate=grasp, arm=holding_arm),
        ]
        for index, plane in enumerate(self.cutting_planes(avocado=avocado)):
            steps += [
                MoveManipulatorAction(
                    arm=holding_arm,
                    goal_pose=self.holding_pose(
                        world_T_hand=world_T_hand,
                        height=self.cutting_height,
                        turn=plane.turn,
                    ),
                ),
                Parallel(
                    nodes=[
                        FixateObjectAction(end_effector=holding_hand),
                        Sequence(
                            nodes=[
                                self.move_knife_to_stroke(
                                    world=world, plane=plane, index=index
                                ),
                                self.cut_slice_off(
                                    avocado=avocado, arm=cutting_arm, index=index
                                ),
                            ]
                        ),
                    ]
                ),
            ]
        steps += [
            ParkArmsAction(arms=[cutting_arm]),
            MoveManipulatorAction(
                arm=holding_arm,
                goal_pose=self.holding_pose(
                    world_T_hand=world_T_hand,
                    height=self.lifting_height,
                    turn=self.final_turn,
                ),
            ),
        ]
        statechart = Statechart(context=context)
        statechart.add_node(node=Sequence(nodes=steps))
        return statechart

    @staticmethod
    def holding_pose(
        *, world_T_hand: Pose3Dimensional, height: float, turn: float
    ) -> Pose3Dimensional:
        """
        :param world_T_hand: Where the hand grasped the avocado, on its long axis.
        :param height: How far the hand is raised from there, in meters.
        :param turn: How far the avocado is turned about its long axis, in radians.
        :return: The pose of the hand.
        """
        raised = world_T_hand.to_np().copy()
        raised[2, 3] += height
        rotation = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            roll=-turn
        ).to_np()
        raised[:3, :3] = rotation[:3, :3] @ raised[:3, :3]
        return HomogeneousTransformationMatrix3Dimensional(
            raised, reference_frame=world_T_hand.reference_frame
        ).pose

    @staticmethod
    def move_knife_to_stroke(
        *, world: World, plane: CuttingPlane, index: int, clearance: float = 0.04
    ) -> CartesianPose:
        """
        :param world: The world with the knife.
        :param plane: Where the knife is going to cut.
        :param index: Which one of :meth:`cutting_planes` this is.
        :param clearance: How far from the avocado the knife waits, in meters.
        :return: The motion of the knife to where its stroke begins, because the path of a
            cut is joined at its closest point.
        """
        [knife] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=CuttingKnife
        )
        return CartesianPose(
            kinematic_chain=KinematicChain(root=world.root, tip=knife.get_tool_frame()),
            goal_pose=Pose3Dimensional.from_xyz_rpy(
                z=plane.stroke_length / 2 + clearance,
                yaw=np.pi / 2,
                reference_frame=world.get_body_by_name(name=f"cutting_guide_{index}"),
            ),
        )

    def cut_slice_off(self, *, avocado: Avocado, arm: Arm, index: int) -> Parallel:
        """
        :param avocado: The avocado, held by the other arm.
        :param arm: The arm with the knife.
        :param index: Which one of :meth:`cutting_planes` to cut along.
        :return: The cut, during which the avocado is split once the knife is through.
        """
        world = avocado.root._world
        [knife] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=CuttingKnife
        )
        model = mujoco.MjSpec.from_file(str(SceneFile.SOLID_AVOCADO))
        skin, flesh, pit, _ = model.body(avocado.root.name.name).geoms
        return Parallel(
            nodes=[
                HeldObjectCuttingAction(
                    object_to_cut=world.get_body_by_name(name=f"cutting_guide_{index}"),
                    arm=arm,
                    tool=knife,
                    technique=CuttingTechnique.SLICE,
                    number_of_cuts_on_local_x_axis=1,
                ),
                self.cut_through_type(
                    avocado=avocado,
                    knife=knife,
                    simulation=self.simulation,
                    cut_off=world.get_body_by_name(name=f"avocado_slice_{index}"),
                    densities=[skin.density, flesh.density, pit.density],
                ),
            ]
        )
