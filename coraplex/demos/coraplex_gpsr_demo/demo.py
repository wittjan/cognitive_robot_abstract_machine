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

import numpy as np
from typing_extensions import TYPE_CHECKING

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.composite.facing import FaceAndLookAtAction
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndPickUpAction,
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.core.navigation import (
    FaceAtAction,
    LookAtAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.monitors import Log
from cramph.statechart import Statechart
from cramspeech.inference.plan import InstructionPlans, PlanAction, PlanStep
from cramspeech.inference.plan_model import PlanModel
from cramspeech.microphone import Microphone
from cramspeech.speech_recognizer import SpeechRecognizer
from cramspeech.transcription import WhisperTranscriber
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Pose
from semantic_digital_twin.adapters.package_resolver import SearchPathFileResolver
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Human,
    Milk,
    Room,
)
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world_description.connections import FixedConnection

from exceptions import UnsupportedPlanStep

if TYPE_CHECKING:
    from coraplex.plans.executors import PlanExecutor
    from cramph.context import ContextExtension, StatechartContext
    from cramph.node import StatechartNode
    from semantic_digital_twin.robots.robot_parts import AbstractRobot
    from semantic_digital_twin.semantic_annotations.mixins import (
        HasRootBody,
        HasSupportingSurface,
    )
    from semantic_digital_twin.world import World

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

    executor_type: type[PlanExecutor] = KinematicallySimulatedPlanExecutor
    """
    The executor running the plans.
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

    obstacle_clearance: float = 0.1
    """
    How much further than its base radius the HSR keeps away from furniture and walls
    while it drives between them, in meters, so that its arm passes them too.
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
        Stand the milk on the kitchen island and the person at :attr:`person_pose`.
        """
        self.spawn_person(world=world)
        milk = Milk.get_annotation_specification(
            name=SceneName.MILK,
            root_specification=BodySpecification.mesh(
                SceneName.MILK, str(SceneFile.MILK)
            ),
            parent_connection_specification=Connection6DoFSpecification(),
        ).spawn(world)
        kitchen_island = world.get_semantic_annotation_by_name(SceneName.MILK_START)
        milk.root.parent_connection.origin = self.find_free_pose(
            surface=kitchen_island, placed=milk
        ).homogeneous_matrix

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
    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        return [RobotAccess(robot=robot)]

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
                return MoveAndPlaceAction.from_reachable_goal_pose(
                    graspable=graspable,
                    goal_pose=self.find_free_pose(surface=surface, placed=graspable),
                    arm=arm,
                    context=context,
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
    def find_free_pose(*, surface: HasSupportingSurface, placed: HasRootBody) -> Pose:
        """
        :param surface: What `placed` is to stand on.
        :param placed: The object to stand on `surface`.
        :return: The free spot of `surface` that `placed` stands on nearest to the
            world's origin, where the robot starts, so that it reaches the spot from the
            side it comes from.
        """
        world = surface._world
        spots = [
            world.transform(spot, world.root)
            for spot in surface.sample_points_from_surface(body_to_sample_for=placed)
        ]
        nearest = min(spots, key=lambda spot: np.linalg.norm(spot.to_np()[:2]))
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
