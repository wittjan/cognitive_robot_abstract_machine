"""
The HSR hears an instruction, lets the plan model write plans for it and performs them
in the kitchen environment, with a milk carton on the kitchen island and a person.

Run it from this folder with the plan model, saying the instruction when asked::

    python demo.py ~/models/plan-q4.gguf

or give the instruction as text, and follow the run in cramera::

    cramera-live demo.py -- ~/models/plan-q4.gguf --instruction "Bring the milk from the sideboard to the dining table and ask the person in the kitchen what their favorite drink is"
"""

from __future__ import annotations

import argparse
import logging
from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from typing_extensions import TYPE_CHECKING

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.plans.plan_transformation import PlanRewriting, PlanTransformation
from coraplex.plans.underspecified import ActionTrial
from coraplex.robot_plans.actions.composite.facing import FaceAndLookAtAction
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndPickUpAction,
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.core.exceptions import NavigationGoalOutsideFreeSpace
from coraplex.robot_plans.actions.core.navigation import (
    DrivesBase,
    FaceAtAction,
    LookAtAction,
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.monitors import Log
from cramph.statechart import Statechart
from cramspeech.inference.plan import InstructionPlans, PlanAction, PlanStep
from cramspeech.inference.plan_model import PlanModel
from cramspeech.microphone import Microphone
from cramspeech.speech_recognizer import SpeechRecognizer
from cramspeech.transcription import WhisperTranscriber
from giskardpy.motion_control import MotionControl
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Pose,
    RotationMatrix,
)
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.adapters.package_resolver import SearchPathFileResolver
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.robots.exceptions import MissingMobileBaseError
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_part_mixins import HasMobileBase, HasTwoFingers
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import HasSupportingSurface
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Floor,
    Human,
    Milk,
    Room,
    SemanticEnvironmentAnnotation,
    Wall,
)
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.contact import ContactParameters
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.graph_of_convex_sets.adjoining import (
    AdjoiningFreeSpaces,
    PlaceInFreeSpace,
)
from semantic_digital_twin.world_description.graph_of_convex_sets.boxes import (
    PlanarGraphOfBoundingBoxes,
)
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
)

from exceptions import UnsupportedPlanStep

if TYPE_CHECKING:
    from coraplex.plans.executors import PlanExecutor
    from coraplex.plans.underspecified import SubtreeRebuild
    from cramph.context import ContextExtension, StatechartContext
    from cramph.executor import ExecutorExtension
    from cramph.node import StatechartNode
    from krrood_spatial_math.spatial_types import Point2
    from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.world_entity import Body

# %% the scene


class SceneFile(PathEnumeration):
    """
    The files the scene is built from, under the coraplex resources.
    """

    MILK = Path(__file__).resolve().parents[2] / "resources" / "objects" / "milk.stl"
    """
    The mesh of the milk carton.
    """

    PERSON = (
        Path(__file__).resolve().parents[2]
        / "resources"
        / "objects"
        / "human"
        / "human.urdf"
    )
    """
    The rigid human, whose meshes lie beside it.
    """


class SceneName(StrEnum):
    """
    The names of the scene's entities the demonstration relies on.
    """

    MILK = "milk"
    """
    The milk carton the HSR can carry.
    """

    MILK_START = "sideboard"
    """
    The worktop of the kitchen island, which the milk starts on.
    """

    PERSON = "person"
    """
    The person standing in the kitchen, as a plan step calls them.
    """


# %% physics workarounds


def bodies_between_fingers(
    *, gripper: HasTwoFingers, sample_size: int = 100
) -> set[Body]:
    """
    :param gripper: The two-fingered gripper whose grasp gap is checked.
    :param sample_size: Number of points sampled per fingertip mesh for ray casting.
    :return: Free-floating bodies hit by rays between the thumb and finger tips of
        `gripper`.
    """
    thumb_mesh = gripper.thumb.tip.collision.combined_mesh.copy()
    finger_mesh = gripper.finger.tip.collision.combined_mesh.copy()
    thumb_mesh.apply_transform(gripper.thumb.tip.global_transform.to_np())
    finger_mesh.apply_transform(gripper.finger.tip.global_transform.to_np())
    finger_points = trimesh.sample.sample_surface(finger_mesh, sample_size)[0]
    thumb_points = trimesh.sample.sample_surface(thumb_mesh, sample_size)[0]
    intersections = gripper._world.ray_tracer.ray_test(
        finger_points, thumb_points, multiple_hits=True
    )
    ray_lengths = np.linalg.norm(thumb_points - finger_points, axis=1)
    hit_distances = np.linalg.norm(
        intersections.hit_points - finger_points[intersections.ray_indices], axis=1
    )
    fingers = set(gripper.finger.bodies) | set(gripper.thumb.bodies)
    return {
        body
        for ray_index, body, distance in zip(
            intersections.ray_indices, intersections.bodies, hit_distances
        )
        if body not in fingers
        and distance <= ray_lengths[ray_index]
        and isinstance(body.parent_connection, Connection6DoF)
    }


def navigable_space_without_held_bodies(
    *,
    floor: Floor,
    robot: AbstractRobot,
    margin: float,
    excluded_bodies: set[Body],
    height_clearance: float = 0.01,
) -> PlanarGraphOfBoundingBoxes:
    """
    :param floor: The floor over which navigable free space is built.
    :param robot: The robot driving on `floor`.
    :param margin: Additional radial obstacle clearance beyond the base radius, in
        meters.
    :param excluded_bodies: Free-floating held bodies omitted from obstacle blocking.
    :param height_clearance: Vertical clearance above `floor`, in meters.
    :raises MissingMobileBaseError: If `robot` has no mobile base.
    :return: Navigable free space above `floor` excluding `excluded_bodies`.
    """
    if not isinstance(robot, HasMobileBase):
        raise MissingMobileBaseError(robot_part=robot)
    if not excluded_bodies:
        return floor.navigable_space(robot=robot, margin=margin)
    world = floor._world
    origin = HomogeneousTransformationMatrix(reference_frame=floor.supporting_surface)
    surface_box = floor.supporting_surface.area.as_bounding_box_collection_at_origin(
        origin
    ).bounding_box()
    robot_height = float(
        robot.as_bounding_box_collection_in_frame(robot.root).bounding_box().scale.z
    )
    surface_top = surface_box.max_z + 2 * height_clearance
    search_space = BoundingBoxCollection(
        [
            VolumetricBoundingBox(
                surface_box.min_x,
                surface_box.min_y,
                surface_top,
                surface_box.max_x,
                surface_box.max_y,
                surface_top + robot_height,
                origin,
            )
        ],
        floor.supporting_surface,
    )
    return PlanarGraphOfBoundingBoxes.free_space_from_semantic_annotation(
        search_space=search_space,
        semantic_obstacle_annotation=SemanticEnvironmentAnnotation(
            root=world.root, _world=world
        ),
        bloat_obstacles=robot.mobile_base.base_radius + margin,
        obstacle_height_clearance=height_clearance,
        excluded_bodies=excluded_bodies,
    )


@dataclass(kw_only=True)
class FrictionAwareActionTrial(ActionTrial):
    """
    Runs a kinematic action trial with friction-held bodies temporarily attached to
    their gripper so kinematic teleporting carries them along.
    """

    @called_positionally
    def succeeds(self, rebuild: SubtreeRebuild) -> bool:
        """
        Differs from :meth:`~coraplex.plans.underspecified.ActionTrial.succeeds` in
        moving friction-held bodies under their gripper tool frame for the duration of
        the kinematic trial.
        """
        picked_body_ids = {
            candidate.pick_up.grasp_candidate.graspable.root.id
            for candidate in rebuild.candidates.values()
            if isinstance(candidate, MoveAndPickUpAction)
        } | {
            candidate.grasp_candidate.graspable.root.id
            for candidate in rebuild.candidates.values()
            if isinstance(candidate, PickUpAction)
        }
        world = self._copy()
        version = world.get_world_model_manager().version
        with world.reset_state_context():
            try:
                end_effectors = [
                    arm.end_effector
                    for robot in world.get_semantic_annotations_by_type(AbstractRobot)
                    for arm in robot.all_arms
                    if isinstance(arm.end_effector, HasTwoFingers)
                ]
                bodies_to_attach = [
                    (body, end_effector.tool_frame)
                    for end_effector in end_effectors
                    for body in bodies_between_fingers(gripper=end_effector)
                    if body.id not in picked_body_ids
                ]
                if not bodies_to_attach:
                    return super().succeeds(rebuild)
                with world.modify_world():
                    for body, tool_frame in bodies_to_attach:
                        world.move_branch_with_fixed_connection(
                            branch_root=body, new_parent=tool_frame
                        )
                return super().succeeds(rebuild)
            finally:
                world.rollback_to_version(version)


@dataclass(eq=False, repr=False, kw_only=True)
class HeldAwarePathPlanningNavigateAction(PathPlanningNavigateAction):
    """
    Path-planning navigation that omits bodies held by friction in the robot's grippers
    when computing navigable floor space.
    """

    def _waypoints(self) -> list[Point2]:
        """
        Differs from
        :meth:`~coraplex.robot_plans.actions.core.navigation.PathPlanningNavigateAction._waypoints`
        in excluding friction-held bodies from navigable obstacle computation.
        """
        excluded_bodies = {
            body
            for arm in self.robot.all_arms
            if isinstance(arm.end_effector, HasTwoFingers)
            for body in bodies_between_fingers(gripper=arm.end_effector)
        }
        start_floor = self._floor
        target_position = self.world.transform(
            self.planar_goal_pose.position, self.world.root
        )
        level_floors = self._floors_level_with(floor=start_floor)
        target_floor = next(
            (
                floor
                for floor in level_floors
                if self._footprint_contains(floor=floor, position=target_position)
            ),
            start_floor,
        )
        floors = [start_floor] if target_floor is start_floor else level_floors
        free_spaces = [
            navigable_space_without_held_bodies(
                floor=floor,
                robot=self.robot,
                margin=self.obstacle_clearance,
                excluded_bodies=excluded_bodies,
            )
            for floor in floors
        ]
        start_free_space = free_spaces[floors.index(start_floor)]
        goal_free_space = free_spaces[floors.index(target_floor)]
        target_in_free_space = self.world.transform(
            target_position, goal_free_space.search_space.reference_frame
        )
        if not goal_free_space.is_free(point=target_in_free_space):
            raise NavigationGoalOutsideFreeSpace(goal=self.planar_goal_pose)
        return AdjoiningFreeSpaces(
            world=self.world, free_spaces=free_spaces
        ).path_from_to(
            start=PlaceInFreeSpace(
                free_space=start_free_space,
                position=start_free_space.nearest_free_point(
                    point=self._start_position
                ),
            ),
            goal=PlaceInFreeSpace(free_space=goal_free_space, position=target_position),
        )


@dataclass(kw_only=True)
class UseHeldAwarePathPlanning(PlanTransformation[DrivesBase]):
    """
    Rewrites base drives into :class:`HeldAwarePathPlanningNavigateAction` so straight
    drives inside composite actions plan around furniture and ignore held objects.
    """

    obstacle_clearance: float = 0.1
    """
    Obstacle clearance used when rewriting plain :class:`NavigateAction` steps, in
    meters.
    """

    @called_positionally
    def is_applicable(self, plan_node: DrivesBase) -> bool:
        return type(plan_node) in (NavigateAction, PathPlanningNavigateAction)

    @called_positionally
    def apply(self, plan_node: DrivesBase) -> None:
        clearance = (
            plan_node.obstacle_clearance
            if isinstance(plan_node, PathPlanningNavigateAction)
            else self.obstacle_clearance
        )
        plan_node.statechart.replace(
            node=plan_node,
            replacement=HeldAwarePathPlanningNavigateAction(
                planar_goal_pose=plan_node.planar_goal_pose,
                threshold=plan_node.threshold,
                obstacle_clearance=clearance,
            ),
        )


@dataclass(eq=False, repr=False, kw_only=True)
class ApproachAlignedPlaceAction(PlaceAction):
    """
    A place action whose target yaw is aligned with the horizontal direction from the
    robot to the placement target so the gripper approaches from in front of the robot.
    """

    def on_start(self) -> None:
        """
        Differs from :meth:`~coraplex.robot_plans.actions.core.placing.PlaceAction.on_start`
        in aligning :attr:`goal_pose` around the vertical toward the robot-to-target
        heading before computing :attr:`_tool_goals`.
        """
        super().on_start()
        end_effector = self.arm.end_effector
        grasp = GraspCandidate(
            self.graspable,
            end_effector.body_T_grasp(
                body=self.graspable.root,
                tool_P_grasp=end_effector.tool_P_grasp_when_closed,
            ),
        )
        aligned_goal = self._goal_aligned_with_approach(grasp=grasp)
        place_sequence = self.grasp_pose_sequence(
            reference_T_grasp=grasp.moved_to(aligned_goal),
            end_effector=end_effector,
            grasp_candidate=grasp,
        )
        for variable_pose, pose in zip(self._tool_goals.poses, place_sequence.poses):
            self.set_variable_pose(variable_pose=variable_pose, value=pose)

    def _goal_aligned_with_approach(
        self,
        *,
        grasp: GraspCandidate,
        minimum_approach: float = 0.1,
        minimum_distance: float = 0.05,
    ) -> Pose:
        """
        :param grasp: The measured grasp on :attr:`graspable`.
        :param minimum_approach: Minimum horizontal norm of the grasp's approach axis
            required to align its yaw.
        :param minimum_distance: Minimum horizontal distance in meters between robot and
            target required to infer the approach heading.
        :return: :attr:`goal_pose` rotated around the vertical so the grasp approaches
            from the robot toward the target.
        """
        world_transform_goal = self.world.transform(
            self.goal_pose.homogeneous_matrix, self.world.root
        )
        grasp_in_world = (
            world_transform_goal @ grasp.grasp_pose.homogeneous_matrix
        ).to_np()
        horizontal_approach = grasp_in_world[:2, 0]
        to_goal = (
            world_transform_goal.position.to_np()[:2]
            - self.robot.root.global_pose.position.to_np()[:2]
        )
        if (
            np.linalg.norm(horizontal_approach) <= minimum_approach
            or np.linalg.norm(to_goal) <= minimum_distance
        ):
            return self.goal_pose
        current_yaw = float(np.arctan2(horizontal_approach[1], horizontal_approach[0]))
        desired_yaw = float(np.arctan2(to_goal[1], to_goal[0]))
        rotated_orientation = (
            RotationMatrix.from_rpy(
                yaw=desired_yaw - current_yaw, reference_frame=self.world.root
            )
            @ world_transform_goal.rotation_matrix
        )
        return Pose(
            position=world_transform_goal.position,
            orientation=rotated_orientation.quaternion,
            reference_frame=self.world.root,
        )


@dataclass(kw_only=True)
class AlignPlaceApproach(PlanTransformation[PlaceAction]):
    """
    Rewrites :class:`PlaceAction` nodes into :class:`ApproachAlignedPlaceAction`.
    """

    @called_positionally
    def is_applicable(self, plan_node: PlaceAction) -> bool:
        return type(plan_node) is PlaceAction

    @called_positionally
    def apply(self, plan_node: PlaceAction) -> None:
        plan_node.statechart.replace(
            node=plan_node,
            replacement=ApproachAlignedPlaceAction(**plan_node.designator_parameter),
        )


@dataclass(kw_only=True)
class PhysicsPlanExecutor(PhysicallySimulatedPlanExecutor):
    """
    Runs plans in MuJoCo physics using friction-aware kinematic trials and a higher
    rest-velocity threshold for squeezed finger spring joints.
    """

    speed_at_rest: float = 0.05
    """
    Fastest degree-of-freedom velocity in rad/s or m/s considered at rest during
    recompilation.
    """

    def __post_init__(self) -> None:
        """
        Differs from
        :meth:`~coraplex.plans.executors.PhysicallySimulatedPlanExecutor.__post_init__`
        in configuring :attr:`child_chooser` with :class:`FrictionAwareActionTrial`.
        """
        super().__post_init__()
        self.child_chooser.trial = FrictionAwareActionTrial(
            executor=self,
            trial_executor_type=self.child_chooser.trial_executor_type,
        )

    def default_executor_extensions(self) -> list[ExecutorExtension]:
        """
        Differs from
        :meth:`~coraplex.plans.executors.SimulatedPlanExecutor.default_executor_extensions`
        in configuring :attr:`~giskardpy.motion_control.MotionControl.speed_at_rest` to
        :attr:`speed_at_rest`.
        """
        extensions = super().default_executor_extensions()
        for extension in extensions:
            if isinstance(extension, MotionControl):
                extension.speed_at_rest = self.speed_at_rest
        return extensions


# %% the demonstration


@dataclass(kw_only=True)
class InstructedDemonstration(RobotDemonstration):
    """
    The HSR says what it will do and performs the plans the plan model wrote for an
    instruction, in the kitchen environment with a milk carton on the kitchen island.
    """

    plans: InstructionPlans
    """
    The plans the HSR performs, in order.
    """

    used_robot: type[AbstractRobot] = HSRB
    """
    The robot that performs the plans.
    """

    ros_node_name: str = "hsr_gpsr_demo"
    """
    Name of the node this demonstration registers.
    """

    executor_type: type[PlanExecutor] = PhysicsPlanExecutor
    """
    The executor running the plans.
    """

    scene_joints_movable: bool = False
    """
    Whether environment furniture joints are movable in physics.
    """

    integrator: mujoco.mjtIntegrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    """
    Time-integration method passed to MuJoCo physics.
    """

    event_segmentation: bool = False
    """
    Whether the events of this run are segmented.
    """

    person_pose: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=4.0, y=-1.0, yaw=np.pi
        )
    )
    """
    Where the person stands in the kitchen, in the world's frame, facing into the
    kitchen.
    """

    friction_cone: mujoco.mjtCone = mujoco.mjtCone.mjCONE_ELLIPTIC
    """
    The friction cone MuJoCo's contacts use: the elliptic cone is the exact one, where
    the default pyramid only approximates it and lets a held carton creep between the
    fingers.
    """

    impedance_ratio: float = 10.0
    """
    How much harder sliding is than pressing in: MuJoCo's own guidance for grasping with
    an elliptic cone.
    """

    no_slip_iterations: int = 10
    """
    Passes MuJoCo spends removing the slip soft contacts leave, so a held carton stays
    where the fingers hold it.
    """

    obstacle_clearance: float = 0.1
    """
    How much further than its base radius the HSR keeps away from furniture and walls
    while it drives between them, in meters, so that its arm passes them too.
    """

    wall_clearance: float = 0.4
    """
    Minimum horizontal distance in meters between sampled placement poses and walls.
    """

    edge_clearance: float = 0.08
    """
    Minimum horizontal inset in meters from a surface's edges for sampled poses.
    """

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=KitchenEnvironment())

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(semantic_annotation_type=self.used_robot)

    @called_positionally
    def is_scene_populated(self, world: World) -> bool:
        return world.is_kinematic_structure_entity_in_world_by_name(SceneName.MILK)

    @called_positionally
    def populate_scene(self, world: World) -> None:
        """
        Stand the milk on the kitchen island, stand the person at :attr:`person_pose`,
        and precompute supporting surfaces before starting simulation.
        """
        self.spawn_person(world=world)
        milk = Milk.get_annotation_specification(
            name=SceneName.MILK,
            root_specification=BodySpecification.mesh(
                SceneName.MILK, str(SceneFile.MILK)
            ),
            parent_connection_specification=Connection6DoFSpecification(),
        ).spawn(world)
        ContactParameters.create_for_grasped_object().apply_to([milk.root])
        kitchen_island = world.get_semantic_annotation_by_name(SceneName.MILK_START)
        milk.root.parent_connection.origin = self.find_free_pose(
            surface=kitchen_island,
            placed=milk,
            wall_clearance=self.wall_clearance,
            edge_clearance=self.edge_clearance,
        ).homogeneous_matrix
        with world.modify_world():
            for surface in world.get_semantic_annotations_by_type(HasSupportingSurface):
                if surface.supporting_surface is None:
                    surface.calculate_supporting_surface()

    def spawn_person(self, *, world: World) -> Human:
        """
        :param world: The world the person is added to.
        :return: The person, a rigid human standing at :attr:`person_pose`.
        """
        person = URDFParser.from_file(
            str(SceneFile.PERSON),
            path_resolver=SearchPathFileResolver(
                root_directories=[str(SceneFile.PERSON.parent)]
            ),
        ).create_world()
        root_name = person.root.name
        world.merge_world(
            person,
            root_connection=FixedConnection(
                parent=world.root,
                child=person.root,
                parent_T_connection_expression=deepcopy(self.person_pose),
            ),
        )
        human = Human(
            name=PrefixedName(SceneName.PERSON),
            root=world.get_body_by_name(root_name),
        )
        with world.modify_world():
            world.add_semantic_annotation(human)
        return human

    @called_positionally
    def build_simulation(self, world: World) -> MujocoSim:
        """
        Build the physics of :meth:`RobotDemonstration.build_simulation` with
        :attr:`integrator`, :attr:`friction_cone`, :attr:`impedance_ratio` and
        :attr:`no_slip_iterations`.
        """
        return MujocoSim(
            world=world,
            headless=self.headless,
            integrator=self.integrator,
            cone=self.friction_cone,
            impratio=self.impedance_ratio,
            noslip_iterations=self.no_slip_iterations,
        )

    @called_positionally
    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        return [
            RobotAccess(robot=robot),
            PlanRewriting(
                transformations=[
                    UseHeldAwarePathPlanning(
                        obstacle_clearance=self.obstacle_clearance
                    ),
                    AlignPlaceApproach(),
                ]
            ),
        ]

    @called_positionally
    def build_statechart(self, context: StatechartContext) -> Statechart:
        """
        Park the arm, then for each plan log its summary and perform its steps.
        """
        robot = context.require_extension(extension_type=RobotAccess).robot
        nodes = [ParkArmsAction(arms=robot.all_arms)]
        for plan in self.plans.plans:
            nodes.append(Log(message=plan.summary))
            nodes.extend(
                self.build_action(step=step, context=context) for step in plan.steps
            )
        statechart = Statechart(context=context)
        statechart.add_node(node=Sequence(nodes=nodes))
        return statechart

    def build_action(
        self, *, step: PlanStep, context: StatechartContext
    ) -> StatechartNode:
        """
        :param step: A step of a plan, naming what it acts on as spoken.
        :param context: The context of the plan, whose robot performs the step.
        :return: The action carrying out `step`, with what it names found in the world.
        :raises UnsupportedPlanStep: If the demonstration cannot perform the step.
        """
        world = context.world
        [arm] = context.require_extension(extension_type=RobotAccess).robot.all_arms
        match step.action:
            case PlanAction.SAY:
                return Log(message=step.text)
            case PlanAction.NAVIGATE if step.location is not None:
                destination = self.find_annotation(
                    spoken_name=step.location, world=world
                )
                if isinstance(destination, Room):
                    destination = destination.floor
                return PathPlanningNavigateAction.from_reachable_target(
                    target_pose=Pose(reference_frame=destination.root),
                    arm=arm,
                    context=context,
                    obstacle_clearance=self.obstacle_clearance,
                )
            case PlanAction.FIND if step.person is not None:
                person = Pose(
                    reference_frame=self.find_annotation(
                        spoken_name=step.person, world=world
                    ).root
                )
                return Sequence(
                    nodes=[
                        PathPlanningNavigateAction.from_reachable_target(
                            target_pose=person,
                            arm=arm,
                            context=context,
                            obstacle_clearance=self.obstacle_clearance,
                        ),
                        FaceAndLookAtAction(
                            face_at=FaceAtAction(look_target=person),
                            look_at=LookAtAction(look_target=person),
                        ),
                    ]
                )
            case PlanAction.PICK_UP:
                return MoveAndPickUpAction.from_graspable_by_closest_grasps(
                    graspable=self.find_annotation(
                        spoken_name=step.object_name, world=world
                    ),
                    arm=arm,
                    context=context,
                )
            case PlanAction.PLACE:
                graspable = self.find_annotation(
                    spoken_name=step.object_name, world=world
                )
                surface = self.find_annotation(spoken_name=step.location, world=world)
                robot = context.require_extension(extension_type=RobotAccess).robot
                return Sequence(
                    nodes=[
                        MoveAndPlaceAction.from_reachable_goal_pose(
                            graspable=graspable,
                            goal_pose=self.find_free_pose(
                                surface=surface,
                                placed=graspable,
                                wall_clearance=self.wall_clearance,
                                edge_clearance=self.edge_clearance,
                            ),
                            arm=arm,
                            context=context,
                        ),
                        ParkArmsAction(arms=robot.all_arms),
                    ]
                )
        raise UnsupportedPlanStep(step=step)

    @staticmethod
    def find_annotation(*, spoken_name: str, world: World) -> HasRootBody:
        """
        :param spoken_name: What a plan step calls something, such as ``dining table``.
        :param world: The world the plan is performed in.
        :return: The semantic annotation of `world` whose name is `spoken_name` with
            underscores for its spaces.
        """
        return world.get_semantic_annotation_by_name(spoken_name.replace(" ", "_"))

    @staticmethod
    def find_free_pose(
        *,
        surface: HasSupportingSurface,
        placed: HasRootBody,
        wall_clearance: float = 0.4,
        edge_clearance: float = 0.08,
    ) -> Pose:
        """
        :param surface: What `placed` is to stand on.
        :param placed: The object to stand on `surface`.
        :param wall_clearance: Minimum horizontal distance in meters from walls.
        :param edge_clearance: Minimum horizontal inset in meters from `surface` edges.
        :return: A free spot of `surface` clear of walls and edges and nearest to the
            world's origin, so the robot approaches from open space.
        """
        world = surface._world
        spots = [
            world.transform(spot, world.root)
            for spot in surface.sample_points_from_surface(body_to_sample_for=placed)
        ]
        wall_boxes = [
            wall.root.collision.as_bounding_box_collection_in_frame(
                world.root
            ).bounding_box()
            for wall in world.get_semantic_annotations_by_type(Wall)
            if wall.root.has_collision()
        ]
        clear_spots = (
            [
                spot
                for spot in spots
                if min(
                    float(
                        np.hypot(
                            max(
                                box.min_x - float(spot.x),
                                0.0,
                                float(spot.x) - box.max_x,
                            ),
                            max(
                                box.min_y - float(spot.y),
                                0.0,
                                float(spot.y) - box.max_y,
                            ),
                        )
                    )
                    for box in wall_boxes
                )
                >= wall_clearance
            ]
            if wall_boxes
            else spots
        )
        clear_spots = clear_spots or spots
        if surface.root.has_collision():
            surface_box = surface.root.collision.as_bounding_box_collection_in_frame(
                world.root
            ).bounding_box()
            inset_spots = [
                spot
                for spot in clear_spots
                if surface_box.min_x + edge_clearance
                <= float(spot.x)
                <= surface_box.max_x - edge_clearance
                and surface_box.min_y + edge_clearance
                <= float(spot.y)
                <= surface_box.max_y - edge_clearance
            ]
            clear_spots = inset_spots or clear_spots
        nearest = min(clear_spots, key=lambda spot: np.linalg.norm(spot.to_np()[:2]))
        return Pose(position=nearest, reference_frame=world.root)


# %% running the demonstration


class CommandLineArgument(StrEnum):
    """
    The arguments of this demonstration's command line.
    """

    PLAN_MODEL = "plan_model"
    """
    The GGUF file of the plan model.
    """

    INSTRUCTION = "instruction"
    """
    The instruction as text, given as ``--instruction``, instead of hearing it.
    """


def hear_instruction(*, timeout: float = 60.0) -> str:
    """
    :param timeout: How long to wait for the instruction to begin, in seconds.
    :return: The next sentence spoken into the default microphone.
    """
    logging.getLogger(__name__).info("Say the instruction.")
    recognizer = SpeechRecognizer(
        microphone=Microphone(), transcriber=WhisperTranscriber()
    )
    return recognizer.hear_next_utterance(timeout=timeout).text


def main(*, plan_model: Path, instruction: str | None = None) -> World:
    """
    Run the demonstration.

    :param plan_model: The GGUF file of the plan model.
    :param instruction: The instruction, or ``None`` to hear it from the microphone.
    :return: The world the HSR performed the plans in.
    """
    instruction = instruction or hear_instruction()
    plans = PlanModel(model_path=plan_model).write_plans(instruction)
    logging.getLogger(__name__).info("%s -> %s", instruction, plans)
    return InstructedDemonstration(plans=plans).run()


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.INFO)
    parser = argparse.ArgumentParser(
        description="Let the HSR carry out a spoken instruction in the kitchen."
    )
    parser.add_argument(CommandLineArgument.PLAN_MODEL, type=Path)
    parser.add_argument(f"--{CommandLineArgument.INSTRUCTION}")
    arguments = vars(parser.parse_args())
    main(
        plan_model=arguments[CommandLineArgument.PLAN_MODEL].expanduser(),
        instruction=arguments[CommandLineArgument.INSTRUCTION],
    )
