"""
The HSR carries out the instructions of an operator in MuJoCo physics, seeing through
RoboKudo; see the README for how to run it and ``demo.py`` for the kinematic version.
"""

from __future__ import annotations

# %% imports
import logging
from dataclasses import dataclass
from datetime import timedelta

import mujoco
from typing_extensions import Iterable

from coraplex.plans.executors import ForwardDrivingPlanExecutor, PlanExecutor
from coraplex.plans.plan_transformation import PlanTransformation
from coraplex.robot_plans.plan_transformations import DetectWithRoboKudo
from cramspeech.piper import Speaker
from cramspeech.planning_core.conversation import InstructionPlanner
from demo import (
    GpsrDemonstration,
    create_speech_recognizer,
    parse_instructions,
    resolve_plan_model,
)
from krrood.patterns.called_positionally import called_positionally
from robokudo.analysis_engine_process import AnalysisEngineModule, AnalysisEngineProcess
from robokudo.io.simulated_camera import RoboKudoSimulatedPerception
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.robots.hsrb import HSRBHeadRGBDCamera
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.contact import ContactParameters


# %% the demonstration


@dataclass(kw_only=True)
class MujocoGpsrDemonstration(GpsrDemonstration):
    """
    The HSR carries out operator instructions in MuJoCo physics with RoboKudo
    perception.
    """

    executor_type: type[PlanExecutor] = ForwardDrivingPlanExecutor
    """
    Drives the HSR forward in MuJoCo physics.
    """

    scene_joints_movable: bool = False
    """
    Keeps kitchen doors and drawers fixed in the physical simulation.
    """

    headless: bool = True
    """
    Whether MuJoCo and RoboKudo run without windows of their own.
    """

    friction_cone: mujoco.mjtCone = mujoco.mjtCone.mjCONE_ELLIPTIC
    """
    The shape of the friction cone, elliptic to hold objects between the fingers.
    """

    impedance_ratio: float = 10.0
    """
    How much harder sliding is than pressing in.
    """

    no_slip_iterations: int = 10
    """
    Passes spent removing the slip that soft contacts leave.
    """

    integrator: mujoco.mjtIntegrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    """
    How MuJoCo integrates the physics.
    """

    constraint_jacobian: mujoco.mjtJacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    """
    How MuJoCo stores the Jacobian of the contacts and other constraints.
    """

    @called_positionally
    def populate_scene(self, world: World) -> None:
        """
        Differs from :meth:`~demo.GpsrDemonstration.populate_scene` in configuring grasp
        contact parameters on loose objects for MuJoCo friction.
        """
        super().populate_scene(world=world)
        ContactParameters.create_for_grasped_object().apply_to(
            [
                graspable.root
                for graspable in world.get_semantic_annotations_by_type(IsGraspable)
            ]
        )

    def plan_transformations(self) -> list[PlanTransformation]:
        """
        Differs from :meth:`~demo.GpsrDemonstration.plan_transformations` in adding
        :class:`~coraplex.robot_plans.plan_transformations.DetectWithRoboKudo` when
        :attr:`simulated_perception` is configured.
        """
        transformations = super().plan_transformations()
        if self.simulated_perception is not None:
            transformations.append(DetectWithRoboKudo())
        return transformations

    @called_positionally
    def build_simulation(self, world: World) -> MujocoSim:
        """
        Differs from
        :meth:`~coraplex.demonstrations.RobotDemonstration.build_simulation` in
        configuring elliptic friction contacts and sparse implicit integration.
        """
        return MujocoSim(
            world=world,
            headless=self.headless,
            cone=self.friction_cone,
            impratio=self.impedance_ratio,
            noslip_iterations=self.no_slip_iterations,
            integrator=self.integrator,
            jacobian=self.constraint_jacobian,
        )


# %% running it


def main(
    instructions: Iterable[str] | None = None,
    plan_model: InstructionPlanner | None = None,
    headless: bool = True,
    speaks: bool = True,
    speech_threshold: float = 0.7,
    perception_startup_timeout: timedelta = timedelta(minutes=10),
) -> World:
    """
    Run the MuJoCo physics demonstration with RoboKudo perception.

    :param instructions: Written instructions, or ``None`` to listen via microphone.
    :param plan_model: Planner to use, or ``None`` to download the default model.
    :param headless: Whether MuJoCo and RoboKudo run without windows.
    :param speaks: Whether the robot speaks out loud on this computer.
    :param speech_threshold: Voice activity threshold for the microphone detector.
    :param perception_startup_timeout: Time allowed for RoboKudo to start up.
    :return: The world after carrying out the instructions.
    """
    logging.getLogger().setLevel(logging.INFO)
    return MujocoGpsrDemonstration(
        plan_model=resolve_plan_model(plan_model=plan_model),
        written_instructions=instructions,
        recognizer=create_speech_recognizer(
            instructions=instructions, speech_threshold=speech_threshold
        ),
        speaker=Speaker() if speaks else None,
        headless=headless,
        simulated_perception=RoboKudoSimulatedPerception(
            camera_type=HSRBHeadRGBDCamera,
            analysis_engine=AnalysisEngineProcess(
                analysis_engine=AnalysisEngineModule.OBJECT_DETECTION,
                shows_views=not headless,
                startup_timeout=perception_startup_timeout,
            ),
        ),
    ).run()


if __name__ == "__main__":
    main(instructions=parse_instructions(description=__doc__))
