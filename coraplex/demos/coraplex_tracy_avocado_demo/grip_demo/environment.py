"""
A Gymnasium environment in which Tracy's left hand grips an avocado and lifts it without
squashing it, registered as ``AvocadoGrip-v0``.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass, field
from enum import StrEnum

import gymnasium
import mujoco
import numpy as np
from gymnasium import spaces
from typing_extensions import TYPE_CHECKING

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.core.pick_up import ReachAction
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor, SteppedSimulationPacer
from cramph.statechart import Statechart
from grip_demo.conditions import (
    AvocadoConditions,
    SimulatedAvocado,
)
from scene import AvocadoDemonstration
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from giskardpy.motion_statechart.tasks.gripper import MoveGripper
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood.patterns.classproperty import classproperty
from krrood.symbolic_math.symbolic_math import FloatVariable
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Avocado
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

if TYPE_CHECKING:
    from semantic_digital_twin.adapters.multi_sim import (
        MujocoSim,
        MujocoSimulationSnapshot,
    )
    from semantic_digital_twin.robots.robotiq_85_gripper import Robotiq85Gripper
    from semantic_digital_twin.world_description.world_entity import Body

# %% the demonstration that reaches the avocado


@dataclass(kw_only=True)
class AvocadoReachDemonstration(AvocadoDemonstration):
    """
    The left arm reaches over the avocado with its gripper open.
    """

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Reach the avocado, as it lies on the table, from above with the left arm.
        """
        tracy = context.require_extension(extension_type=RobotAccess).robot
        [avocado] = context.world.get_semantic_annotations_by_type(
            semantic_annotation_type=Avocado
        )
        grasp = self.grasp_from_above(
            avocado=avocado,
            distance_from_base=float(avocado.root.inertial.center_of_mass.z),
        )
        statechart = Statechart(context=context)
        statechart.add_node(
            node=ReachAction(
                grasp_candidate=grasp, arm=tracy.left_arm, open_gripper_at_pre_pose=True
            )
        )
        return statechart


# %% what the policy reads and what the environment reports


class ResetOption(StrEnum):
    """
    The options a reset takes.
    """

    CONDITIONS = "conditions"
    """
    The :class:`AvocadoConditions` of the episode, drawn at random if not given.
    """


class InfoKey(StrEnum):
    """
    What the environment reports about an episode next to the observation.
    """

    FIRMNESS = "firmness"
    """
    The firmness of the episode's avocado, in newtons.
    """

    MASS = "mass"
    """
    The mass of the episode's avocado, in kilograms.
    """

    FRICTION = "friction"
    """
    The sliding friction of the episode's avocado.
    """

    PRESS_DEPTH = "press_depth"
    """
    How deep the harder pressing fingertip presses the avocado in now, in meters.
    """

    IS_SUCCESS = "is_success"
    """
    Whether the hand is at its full height and the avocado has hardly slipped.
    """


@dataclass(kw_only=True)
class Observation:
    """
    What the policy sees of the hand and the avocado, never the avocado's conditions.
    """

    finger_position: float
    """
    How far the gripper's knuckle joint has turned, in radians.
    """

    finger_velocity: float
    """
    How fast the gripper's knuckle joint turns, in radians per second.
    """

    grip_share: float
    """
    The share of the servo's full torque the last action asked for.
    """

    thumb_force: float
    """
    The normal force of the avocado on the thumb's tip, in newtons.
    """

    finger_force: float
    """
    The normal force of the avocado on the other finger's tip, in newtons.
    """

    commanded_lift: float
    """
    How high the hand is commanded to be above where it started, in meters.
    """

    slip: np.ndarray
    """
    How far the avocado moved in the tool frame since the episode began, in meters.
    """

    def to_array(self) -> np.ndarray:
        """
        :return: The values in the order of the fields, flat.
        """
        return np.hstack(astuple(self)).astype(np.float32)


# %% the environment


@dataclass(eq=False, kw_only=True)
class AvocadoGripEnvironment(gymnasium.Env):
    """
    The left hand of Tracy has reached over an avocado, and lifts it after a delay.

    The reward rises from 0 to 1 with the lift. It falls to 0 as the avocado is pressed
    in as deep as the standard press or slips :attr:`largest_slip`, which ends the
    episode.
    """

    render_mode: str | None = None
    """
    How the scene is shown: ``"human"`` in a MuJoCo viewer, ``"rgb_array"`` as the images
    of :meth:`render`, or not at all.
    """

    render_width: int = 320
    """
    The width of a rendered image, in pixels.
    """

    render_height: int = 240
    """
    The height of a rendered image, in pixels.
    """

    camera_distance: float = 0.5
    """
    How far the camera of :meth:`render` is from the avocado, in meters.
    """

    camera_azimuth: float = 150.0
    """
    The direction the camera of :meth:`render` looks in around the vertical axis, in
    degrees.
    """

    camera_elevation: float = -15.0
    """
    How steeply the camera of :meth:`render` looks down, in degrees.
    """

    lift_delay: float = 1.0
    """
    How long the hand grips before it lifts, in seconds.
    """

    lift_speed: float = 0.1
    """
    How fast the hand lifts, in meters per second.
    """

    lift_height: float = 0.1
    """
    How high the hand lifts the avocado at most, in meters.
    """

    largest_slip: float = 0.03
    """
    How far the avocado may slip in the tool frame before the episode ends, in meters.
    """

    success_slip: float = 0.01
    """
    How far the avocado may slip in the tool frame in an episode that succeeds, in
    meters.
    """

    action_space: spaces.Box = field(init=False)
    """
    The share of the servo's full torque the gripper squeezes with.
    """

    observation_space: spaces.Box = field(init=False)
    """
    The values of an :class:`Observation`.
    """

    demonstration: AvocadoReachDemonstration = field(init=False)
    """
    Builds the scene and owns the simulation.
    """

    executor: StatechartExecutor = field(init=False)
    """
    Ticks the statechart that holds the gripper closed and lifts the hand.
    """

    lift_variable: FloatVariable = field(init=False)
    """
    How high the hand is commanded to be above where it started.
    """

    snapshot: MujocoSimulationSnapshot = field(init=False)
    """
    The simulation as the hand left it over the avocado, which every episode starts
    from.
    """

    avocado: SimulatedAvocado = field(init=False)
    """
    The avocado of the simulation.
    """

    gripper: Robotiq85Gripper = field(init=False)
    """
    The gripper of Tracy's left arm.
    """

    actuator_index: int = field(init=False)
    """
    The index of the gripper's servo in the MuJoCo model.
    """

    full_torque: float = field(init=False)
    """
    The greatest torque the servo is built for, in newton meters.
    """

    camera: mujoco.MjvCamera = field(init=False)
    """
    The camera of :meth:`render`, looking at where the avocado lies.
    """

    renderer: mujoco.Renderer | None = field(init=False, default=None)
    """
    Draws the images of :meth:`render`, once one is asked for.
    """

    conditions: AvocadoConditions = field(init=False)
    """
    The conditions of the current episode.
    """

    slip_reference: np.ndarray = field(init=False)
    """
    Where the avocado lay in the tool frame when the episode began, in meters.
    """

    grip_share: float = field(init=False, default=0.0)
    """
    The share of the servo's full torque the last action asked for.
    """

    steps_taken: int = field(init=False, default=0)
    """
    How many steps the current episode has taken.
    """

    @classproperty
    def metadata(cls) -> dict[str, list[str] | int]:
        """
        What Gymnasium reads about the environment before it builds one.
        """
        return {"render_modes": ["human", "rgb_array"], "render_fps": 100}

    def __post_init__(self) -> None:
        """
        Build the scene, let the hand reach over the avocado and start holding it.
        """
        self.demonstration = AvocadoReachDemonstration(
            headless=self.render_mode != "human"
        )
        world = self.demonstration.build_simulated_world()
        self.demonstration.start_simulation(world=world)
        self.reach_avocado(world=world)
        self.avocado = SimulatedAvocado.from_simulation(simulation=self.simulation)
        [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
        self.gripper = tracy.left_arm.end_effector
        self.find_servo(world=world)
        self.executor = self.build_lift_executor(world=world)
        self.snapshot = self.simulation.take_snapshot()
        self.slip_reference = self.avocado_in_tool_frame()
        self.camera = self.build_camera()
        self.action_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=self.observe().to_array().shape, dtype=np.float32
        )

    @property
    def simulation(self) -> MujocoSim:
        """
        The physics the episodes run in.
        """
        return self.demonstration.simulation

    @property
    def mujoco_model(self) -> mujoco.MjModel:
        """
        The model the physics runs on, which other processes can draw the scene with.
        """
        return self.simulation.simulator._mj_model

    @property
    def joint_positions(self) -> np.ndarray:
        """
        The current position of every joint of :attr:`mujoco_model`, the avocado's free
        joint included.
        """
        return self.simulation.simulator._mj_data.qpos.copy()

    # %% building the scene

    def reach_avocado(self, *, world: World) -> None:
        """
        Let the left arm reach over the avocado with its gripper open.
        """
        executor = self.demonstration.create_executor(world=world)
        executor.compile(
            statechart=self.demonstration.build_statechart(context=executor.context)
        )
        executor.execute()
        executor.close()

    def find_servo(self, *, world: World) -> None:
        """
        Find the servo of the gripper in the model and read its full torque.
        """
        [servo] = [
            actuator
            for actuator in world.actuators
            if self.gripper.knuckle_joint.raw_dof in actuator.dofs
        ]
        name = self.simulation.synchronizer.element_names.element_name(entity=servo)
        self.actuator_index = self.mujoco_model.actuator(name).id
        self.full_torque = float(
            self.mujoco_model.actuator_forcerange[self.actuator_index, 1]
        )

    def build_lift_executor(self, *, world: World) -> StatechartExecutor:
        """
        :return: An executor of the statechart that holds the hand at the commanded lift
            height and the gripper closed. Both nodes are top-level, so neither ends.
        """
        context = StatechartContext(world=world)
        self.lift_variable = FloatVariable("lift")
        context.float_variable_data.register_expression(expression=self.lift_variable)
        goal = self.gripper.tool_frame.global_transform.pose
        goal.z = self.lift_variable + float(goal.z)
        statechart = Statechart(context=context)
        statechart.add_nodes(
            nodes=[
                CartesianPose(
                    kinematic_chain=KinematicChain(
                        root=world.root, tip=self.gripper.tool_frame
                    ),
                    goal_pose=goal,
                ),
                MoveGripper(two_finger_gripper=self.gripper, width=0.0),
            ]
        )
        executor = StatechartExecutor(
            context=context,
            pacer=SteppedSimulationPacer(simulation=self.simulation),
            extensions=[
                MotionControl(
                    qp_controller_config=QPControllerConfig.create_with_physical_simulation_defaults()
                )
            ],
        )
        executor.compile(statechart=statechart)
        return executor

    def build_camera(self) -> mujoco.MjvCamera:
        """
        :return: A free camera looking at the middle between where the avocado lies and
            where it is lifted to, following nothing.
        """
        camera = mujoco.MjvCamera()
        camera.lookat[:] = self.avocado.avocado.root.global_transform.to_np()[:3, 3]
        camera.lookat[2] += self.lift_height / 2
        camera.distance = self.camera_distance
        camera.azimuth = self.camera_azimuth
        camera.elevation = self.camera_elevation
        return camera

    # %% what the hand and the avocado do

    def avocado_in_tool_frame(self) -> np.ndarray:
        """
        :return: Where the avocado's base lies in the gripper's tool frame, in meters.
        """
        return self.simulation.world.compute_forward_kinematics(
            root=self.gripper.tool_frame, tip=self.avocado.avocado.root
        ).to_np()[:3, 3]

    @property
    def commanded_lift(self) -> float:
        """
        How high the hand is commanded to be above where it started, in meters.
        """
        time = self.steps_taken * self.executor.context.require_tick_duration()
        return float(
            np.clip((time - self.lift_delay) * self.lift_speed, 0.0, self.lift_height)
        )

    def normal_force(self, *, contacts: list[dict], tip: Body) -> float:
        """
        :param contacts: The contacts of the avocado.
        :param tip: A fingertip of the gripper.
        :return: The force the avocado presses on the tip with, in newtons.
        """
        tip_name = self.simulation.synchronizer.element_names.element_name(entity=tip)
        return float(
            sum(
                contact["normalForce"]
                for contact in contacts
                if tip_name in (contact["linkNameA"], contact["linkNameB"])
            )
        )

    def observe(self) -> Observation:
        """
        :return: What the policy sees of the hand and the avocado now.
        """
        names = self.simulation.synchronizer.element_names
        thumb, finger = self.gripper.fingertips.both
        avocado_name = names.element_name(entity=self.avocado.avocado.root)
        contacts = self.simulation.simulator.get_contact_points(
            body_names=[
                avocado_name,
                *(names.element_name(entity=tip) for tip in (thumb, finger)),
            ],
            including_children=False,
        ).result
        contacts = [
            contact
            for contact in contacts
            if avocado_name in (contact["linkNameA"], contact["linkNameB"])
        ]
        knuckle = self.simulation.simulator._mj_data.joint(
            names.element_name(entity=self.gripper.knuckle_joint)
        )
        return Observation(
            finger_position=knuckle.qpos[0],
            finger_velocity=knuckle.qvel[0],
            grip_share=self.grip_share,
            thumb_force=self.normal_force(contacts=contacts, tip=thumb),
            finger_force=self.normal_force(contacts=contacts, tip=finger),
            commanded_lift=self.commanded_lift,
            slip=self.avocado_in_tool_frame() - self.slip_reference,
        )

    def build_info(self, *, observation: Observation) -> dict[str, float | bool]:
        """
        :param observation: What the policy sees now.
        :return: The conditions of the episode, how deep the harder pressed fingertip
            presses the avocado in, and whether the avocado is lifted without slipping.
        """
        slip_distance = float(np.linalg.norm(observation.slip))
        return {
            InfoKey.FIRMNESS: self.conditions.firmness,
            InfoKey.MASS: self.conditions.mass,
            InfoKey.FRICTION: self.conditions.friction,
            InfoKey.PRESS_DEPTH: self.conditions.press_depth(
                force=max(observation.thumb_force, observation.finger_force)
            ),
            InfoKey.IS_SUCCESS: bool(
                observation.commanded_lift >= self.lift_height
                and slip_distance < self.success_slip
            ),
        }

    # %% the Gymnasium interface

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict[str, float | bool]]:
        """
        Start an episode with the avocado in the conditions the options give, or in
        random ones.
        """
        super().reset(seed=seed)
        self.simulation.restore_snapshot(snapshot=self.snapshot)
        if options is not None and ResetOption.CONDITIONS in options:
            self.conditions = options[ResetOption.CONDITIONS]
        else:
            self.conditions = AvocadoConditions.sample(random_generator=self.np_random)
        self.conditions.apply_to(simulation=self.simulation, avocado=self.avocado)
        mujoco.mj_forward(self.mujoco_model, self.simulation.simulator._mj_data)
        self.slip_reference = self.avocado_in_tool_frame()
        self.grip_share = 0.0
        self.steps_taken = 0
        observation = self.observe()
        return observation.to_array(), self.build_info(observation=observation)

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, float | bool]]:
        """
        Squeeze with the share of the servo's full torque the action gives and let the
        hand move for one control period.
        """
        self.grip_share = float(action[0])
        self.mujoco_model.actuator_forcerange[self.actuator_index] = (
            self.full_torque * self.grip_share * np.array([-1.0, 1.0])
        )
        self.executor.context.float_variable_data.set_value(
            expression=self.lift_variable, value=self.commanded_lift
        )
        self.executor.tick()
        self.executor.pacer.sleep()
        self.steps_taken += 1
        observation = self.observe()
        info = self.build_info(observation=observation)
        slip_distance = float(np.linalg.norm(observation.slip))
        reward = (
            (observation.commanded_lift / self.lift_height)
            * max(0.0, 1.0 - slip_distance / self.largest_slip)
            * (1.0 - info[InfoKey.PRESS_DEPTH] / self.conditions.standard_press_depth)
        )
        return (
            observation.to_array(),
            reward,
            slip_distance > self.largest_slip,
            False,
            info,
        )

    def render(self) -> np.ndarray | None:
        """
        :return: An image of the avocado and the hand, or ``None`` unless :attr:`render_mode`
            asks for one.
        """
        if self.render_mode != "rgb_array":
            return None
        simulator = self.simulation.simulator
        if self.renderer is None:
            self.renderer = mujoco.Renderer(
                self.mujoco_model, height=self.render_height, width=self.render_width
            )
        self.renderer.update_scene(simulator._mj_data, camera=self.camera)
        return self.renderer.render()

    def close(self) -> None:
        """
        Close the renderer and stop the simulation, once.
        """
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.demonstration.tear_down()


# %% the registration with Gymnasium

gymnasium.register(
    id="AvocadoGrip-v0",
    entry_point="grip_demo.environment:AvocadoGripEnvironment",
    max_episode_steps=300,
)
