"""
Tracy's left arm holds an avocado while the right arm cuts parts off it with a knife.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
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
)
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
from semantic_digital_twin.adapters.multi_sim import (
    ContactCategories,
    GravityCompensation,
    MujocoGeom,
)
from semantic_digital_twin.datastructures.definitions import GripperState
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
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Box, Mesh, Scale
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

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

    .. note:: The knife collides with neither skin nor flesh, and meets the force of
        :class:`BladeResistance` instead.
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

    knife: BodySpecification = field(
        default_factory=lambda: BodySpecification(
            name="knife",
            visual_shapes=Mesh(
                filename="package://iai_objects/objects/big-knife.stl"
            ).as_shape_collection(),
        )
    )
    """
    The knife in the right hand, which collides with nothing.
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

    @abstractmethod
    def cut(
        self, *, avocado: Avocado, arm: Arm, plane: CuttingPlane, index: int
    ) -> StatechartNode:
        """
        :param avocado: The avocado, held by the other arm.
        :param arm: The arm with the knife, which waits where the stroke begins.
        :param plane: Where to cut.
        :param index: Which one of :meth:`cutting_planes` this is.
        :return: The cut, and what it does to the avocado.
        """

    def crosswise_plane(self, *, avocado: Avocado, distance: float) -> CuttingPlane:
        """
        :param avocado: The whole avocado.
        :param distance: A distance from its base along its long axis, in meters.
        :return: The plane straight down through the lying avocado there.
        """
        return CuttingPlane(
            center=np.array([0.0, 0.0, distance]),
            pitch=-np.pi / 2,
            stroke_length=2 * self.radius(avocado=avocado, distance=distance),
        )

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
        to the right gripper, closed from the start, and adding a frame marking where to
        cut for every cut.
        """
        world = super().build_simulated_world()
        [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
        [avocado] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Avocado
        )
        tracy.right_arm.end_effector.get_joint_state_by_type(
            state_type=GripperState.CLOSE
        ).apply_to(world=world)
        planes = self.cutting_planes(avocado=avocado)
        # Mounted at the pitch of the cuts, the knife cuts while the gripper points down.
        knife = self.knife.spawn(
            world=world,
            parent=tracy.right_arm.end_effector.tool_frame,
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                y=-0.1, z=0.01, roll=planes[0].pitch - np.pi / 2, yaw=-np.pi / 2
            ),
        )
        # The annotation adds the knife's tip only to a body that is in a world already.
        with world.modify_world():
            world.add_semantic_annotation(semantic_annotation=CuttingKnife(root=knife))
        for index, plane in enumerate(planes):
            self.cutting_guide(plane=plane, name=f"cutting_guide_{index}").spawn(
                world=world, parent=avocado.root
            )
        return world

    @staticmethod
    def cutting_guide(*, plane: CuttingPlane, name: str) -> BodySpecification:
        """
        :param plane: Where to cut the avocado.
        :param name: The name of the guide.
        :return: An invisible box, placed in the avocado's frame, that a single cut of
            :class:`CuttingAction`, 10 mm before the end of the box, goes through at the
            origin of the box's body.
        """
        box = Box(
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=-0.03),
            scale=Scale(x=0.08, y=0.04, z=plane.stroke_length),
            color=Color.from_red_green_blue(red=0.0, green=0.0, blue=0.0, opacity=0.0),
        )
        box.add_simulator_property(
            simulator_property=MujocoGeom(
                contact_type=ContactCategories.NONE,
                contact_affinity=ContactCategories.NONE,
            )
        )
        x, y, z = plane.center
        return BodySpecification(
            name=name,
            shapes=box.as_shape_collection(),
            inertial=Inertial.negligible(),
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                yaw=plane.turn
            )
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x, y=y, z=z, pitch=plane.pitch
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
        holding_hand = holding_arm.end_effector
        grasp = self.grasp_from_above(
            avocado=avocado, distance_from_base=self.holding_distance
        )
        world_T_hand = holding_hand.tool_frame_goal_for_grasp(
            grasp_pose=grasp.world_T_grasp
        )
        steps = [GraspingAction(grasp_candidate=grasp, arm=holding_arm)]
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
                                self.cut(
                                    avocado=avocado,
                                    arm=cutting_arm,
                                    plane=plane,
                                    index=index,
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
        return (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=world_T_hand.x,
                y=world_T_hand.y,
                z=world_T_hand.z + height,
                roll=-turn,
                reference_frame=world_T_hand.reference_frame,
            )
            @ world_T_hand.to_coordinate_change().rotation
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

    def stroke(
        self, *, avocado: Avocado, arm: Arm, index: int
    ) -> HeldObjectCuttingAction:
        """
        :param avocado: The avocado, held by the other arm.
        :param arm: The arm with the knife.
        :param index: Which one of :meth:`cutting_planes` to cut along.
        :return: The motion of the knife through the avocado and back out of it.
        """
        world = avocado.root._world
        [knife] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=CuttingKnife
        )
        return HeldObjectCuttingAction(
            object_to_cut=world.get_body_by_name(name=f"cutting_guide_{index}"),
            arm=arm,
            tool=knife,
            technique=CuttingTechnique.SLICE,
            number_of_cuts_on_local_x_axis=1,
        )

    @staticmethod
    def densities(*, avocado: Avocado) -> list[float]:
        """
        :param avocado: The avocado.
        :return: The densities of its skin, flesh and pit, in kilograms per cubic meter.
        """
        model = mujoco.MjSpec.from_file(str(SceneFile.SOLID_AVOCADO))
        skin, flesh, pit, _ = model.body(avocado.root.name.name).geoms
        return [skin.density, flesh.density, pit.density]


# %% cutting pieces off


@dataclass(kw_only=True)
class AvocadoSlicingDemonstration(AvocadoKnifeDemonstration, ABC):
    """
    Every cut takes a piece off the avocado.

    .. note:: The avocado is split where the blade is once it is through.
    """

    cut_through_type: type[CutThrough] = CutThrough
    """
    What happens to the avocado where the knife goes through it.
    """

    def build_simulated_world(self) -> World:
        """
        Extends :meth:`AvocadoKnifeDemonstration.build_simulated_world` by the bodies
        that will be cut off, which have no shape and no weight yet.
        """
        world = super().build_simulated_world()
        [avocado] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Avocado
        )
        for index in range(len(self.cutting_planes(avocado=avocado))):
            cut_off = BodySpecification(
                name=f"avocado_slice_{index}",
                connection_specification=Connection6DoFSpecification(),
            ).spawn(world=world)
            cut_off.add_simulator_property(
                simulator_property=GravityCompensation(fraction=1.0)
            )
        return world

    def cut(
        self, *, avocado: Avocado, arm: Arm, plane: CuttingPlane, index: int
    ) -> Parallel:
        stroke = self.stroke(avocado=avocado, arm=arm, index=index)
        return Parallel(
            nodes=[
                stroke,
                self.cut_through_type(
                    avocado=avocado,
                    knife=stroke.tool,
                    simulation=self.simulation,
                    cut_off=avocado.root._world.get_body_by_name(
                        name=f"avocado_slice_{index}"
                    ),
                    densities=self.densities(avocado=avocado),
                ),
            ]
        )
