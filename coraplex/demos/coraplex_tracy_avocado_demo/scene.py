"""
The scene of the avocado demonstrations: an avocado on the table of Tracy's two arms, in
MuJoCo.
"""

from __future__ import annotations

import time
from abc import ABC
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor, PlanExecutor
from cramph.context import ContextExtension
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Avocado
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.inertial_properties import (
    Inertial,
    InertiaTensor,
    PrincipalAxes,
    PrincipalMoments,
)

# %% the avocado model


class SceneFile(PathEnumeration):
    """
    The files the scene is built from.
    """

    SOLID_AVOCADO = (
        Path(str(files("coraplex"))).parent.parent
        / "resources"
        / "objects"
        / "solid_avocado"
        / "model.xml"
    )
    """
    The avocado of skin, flesh and pit, whose only body is the avocado.
    """


# %% the scene


@dataclass(kw_only=True)
class AvocadoDemonstration(RobotDemonstration, ABC):
    """
    Tracy handles an avocado that lies on its table, holding it by friction alone.
    """

    used_robot: type[AbstractRobot] = Tracy
    """
    The robot with the two arms at the table.
    """

    executor_type: type[PlanExecutor] = PhysicallySimulatedPlanExecutor
    """
    The executor performing the plan in MuJoCo.
    """

    avocado_x: float = 0.6
    """
    How far in front of Tracy the avocado's base lies, in meters.
    """

    side_distance: float = 0.25
    """
    How far to the left of Tracy's middle the avocado starts, in meters.
    """

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification.from_mjcf(file_path=str(SceneFile.SOLID_AVOCADO))

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(semantic_annotation_type=self.used_robot)

    def is_scene_populated(self, *, world: World) -> bool:
        return bool(
            world.get_semantic_annotations_by_type(semantic_annotation_type=Avocado)
        )

    def populate_scene(self, *, world: World) -> None:
        """
        Annotate the avocado and give it its real mass.
        """
        [body] = world.root.child_kinematic_structure_entities
        with world.modify_world():
            body.inertial = self.modelled_inertial(
                model=mujoco.MjModel.from_xml_path(str(SceneFile.SOLID_AVOCADO)),
                body_name=body.name.name,
            )
            world.add_semantic_annotations(semantic_annotations=[Avocado(root=body)])

    def build_simulated_world(self) -> World:
        """
        Differs from :meth:`RobotDemonstration.build_simulated_world` in parking the
        arms and laying the avocado on its side on the table, its stem away from Tracy.
        """
        world = super().build_simulated_world()
        [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
        [avocado] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Avocado
        )
        for arm in tracy.all_arms:
            arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
                world=world
            )
        radius = (
            avocado.root.collision.bounding_box_collection_in_frame(
                reference_frame=avocado.root
            )
            .bounding_box()
            .max_x
        )
        avocado.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=self.avocado_x,
                y=self.side_distance,
                z=tracy.table.top_z + radius,
                pitch=np.pi / 2,
                reference_frame=world.root,
            )
        )
        return world

    def build_context_extensions(self, *, world: World) -> list[ContextExtension]:
        [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
        return [RobotAccess(robot=tracy)]

    def build_simulation(self, *, world: World) -> MujocoSim:
        """
        Differs from :meth:`RobotDemonstration.build_simulation` in solving the contacts
        with the options the avocado model was made for.
        """
        options = mujoco.MjSpec.from_file(str(SceneFile.SOLID_AVOCADO)).option
        return MujocoSim(
            world=world,
            headless=self.headless,
            integrator=options.integrator,
            cone=options.cone,
            impratio=options.impratio,
        )

    def tear_down(self) -> None:
        """
        Extends :meth:`RobotDemonstration.tear_down` by waiting until the viewer is
        gone, because it crashes when Python exits before.
        """
        simulation = self.simulation
        super().tear_down()
        if simulation is None:
            return
        viewer = simulation.simulator.renderer
        if not isinstance(viewer, mujoco.viewer.Handle):
            return
        while viewer._sim() is not None:
            time.sleep(0.01)

    @staticmethod
    def modelled_inertial(*, model: mujoco.MjModel, body_name: str) -> Inertial:
        """
        :param model: A MuJoCo model.
        :param body_name: The name of a body of the model.
        :return: The inertial the body has in the model, which MuJoCo computes from the
            densities of its parts.
        """
        body = model.body(body_name)
        return Inertial(
            mass=float(body.mass[0]),
            center_of_mass=Point3Dimensional.from_iterable(data=body.ipos),
            inertia=InertiaTensor.from_principal_moments_and_axes(
                moments=PrincipalMoments(data=body.inertia),
                axes=PrincipalAxes(
                    data=Rotation.from_quat(body.iquat, scalar_first=True).as_matrix()
                ),
            ),
        )

    @staticmethod
    def grasp_from_above(
        *, avocado: Avocado, distance_from_base: float
    ) -> GraspCandidate:
        """
        :param avocado: The avocado, lying on its side.
        :param distance_from_base: How far along the avocado's long axis it is grasped,
            in meters.
        :return: The grasp coming straight down onto the avocado's long axis, the fingers
            closing across it.
        """
        world = avocado.root._world
        long_axis = world.transform(
            spatial_object=Vector3Dimensional.Z(reference_frame=avocado.root),
            target_frame=world.root,
        )
        long_axis.z = 0.0
        long_axis.scale(a=1.0)
        world_T_grasp = Pose3Dimensional(
            position=world.transform(
                spatial_object=Point3Dimensional(
                    0.0, 0.0, distance_from_base, reference_frame=avocado.root
                ),
                target_frame=world.root,
            ),
            orientation=RotationMatrix.from_vectors(
                x=Vector3Dimensional.NEGATIVE_Z(reference_frame=world.root),
                z=long_axis,
                reference_frame=world.root,
            ).quaternion,
            reference_frame=world.root,
        )
        return GraspCandidate(
            graspable=avocado,
            grasp_pose=world.transform(
                spatial_object=world_T_grasp, target_frame=avocado.root
            ),
        )

    @staticmethod
    def resting_pose_at(*, avocado: Avocado, y: float) -> Pose3Dimensional:
        """
        :param avocado: The avocado, at rest on the table.
        :param y: Where along the table's width the avocado is to lie.
        :return: The pose the avocado rests in now, moved along the table to ``y``.
        """
        pose = avocado.root.global_transform.pose
        pose.y = y
        return pose
