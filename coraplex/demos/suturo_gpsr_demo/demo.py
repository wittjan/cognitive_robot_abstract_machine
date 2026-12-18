"""
The HSR carries out the instructions of an operator in a kinematically simulated
kitchen; see the README for how to run it and ``mujoco_demo.py`` for MuJoCo physics.
"""

from __future__ import annotations

# %% imports
import logging
from argparse import ArgumentParser
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import timedelta
from enum import StrEnum
from itertools import groupby
from pathlib import Path

import numpy
from huggingface_hub import hf_hub_download
from typing_extensions import Iterable

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.plan_transformation import PlanRewriting, PlanTransformation
from coraplex.robot_plans.plan_transformations import (
    GetReadyToDriveToPickUp,
    LiftHandAboveSupportBeforePickUp,
)
from coraplex.robot_plans.task_definitions import Command
from coraplex.robot_plans.transformation_by_room import RoomVisitPlanner
from cramph.composites import Sequence
from cramph.context import ContextExtension, StatechartContext
from cramph.statechart import Statechart
from cramspeech.inference.plan_model import PlanModel
from cramspeech.piper import Speaker
from cramspeech.planning_core.conversation import InstructionPlanner
from cramspeech.planning_core.exceptions import PlanLanguageError
from cramspeech.planning_core.plan_language import (
    CommandPlan,
    InstructionPlan,
    NavigateToPersonStep,
    PersonName,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.speech_detection import SpeechDetector
from cramspeech.speech_recognizer import SpeechRecognizer
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.adapters.package_resolver import SearchPathFileResolver
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Cereal,
    Cup,
    Floor,
    Human,
    Milk,
)
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import SemanticAnnotation
from step_mapper import NamedWorld, StayInRoom, StepMapper

logger = logging.getLogger(__name__)


# %% the scene


class SurfaceName(StrEnum):
    """
    The kitchen surfaces the loose objects stand on.
    """

    DESK = "desk"
    """
    The desk in the living room.
    """

    COOKING_TABLE = "cooking_table"
    """
    The table in the bedroom.
    """


class SceneFile(PathEnumeration):
    """
    The meshes of the objects and the model of the operator.
    """

    OBJECTS = Path(__file__).resolve().parents[2] / "resources" / "objects"
    """
    The directory of the models.
    """

    BOWL = OBJECTS / "bowl.stl"
    """
    A bowl.
    """

    CEREAL = OBJECTS / "cereal_box.glb"
    """
    A box of corn flakes.
    """

    CUP = OBJECTS / "jeroen_cup.stl"
    """
    A cup.
    """

    MILK = OBJECTS / "milk_carton.glb"
    """
    A milk carton.
    """

    HUMAN = OBJECTS / "human" / "human.urdf"
    """
    The rigid human, whose meshes lie beside it.
    """

    def object_specification(
        self,
        *,
        annotation_type: type[SemanticAnnotation],
        origin: HomogeneousTransformationMatrix | None = None,
    ) -> SemanticAnnotationWithRootSpecification:
        """
        :param annotation_type: The kind of the object.
        :param origin: Where the mesh lies in the frame of the object, whose origin has
            to be in the middle of the object, since RoboKudo reports the middle.
        :return: The specification of a loose object of the kind with this mesh, named
            after the member.
        """
        name = self._name_.lower()
        return annotation_type.get_annotation_specification(
            name=name,
            root_specification=BodySpecification.mesh(
                name,
                str(self),
                origin=origin,
                connection_specification=Connection6DoFSpecification(),
            ),
        )


class PlanModelSource(StrEnum):
    """
    The Hugging Face repository and weights file of the default plan model.
    """

    REPOSITORY = "wijan/better-plan-v2"
    """
    The Hugging Face repository holding the quantized plan model.
    """

    FILENAME = "plan_model_q4_k_m.gguf"
    """
    The GGUF weights file inside :attr:`REPOSITORY`.
    """


class CommandLineOption(StrEnum):
    """
    The command-line arguments accepted by this demonstration.
    """

    INSTRUCTIONS = "instructions"
    """
    Written instructions passed directly on the command line.
    """


# %% the demonstration


@dataclass(kw_only=True)
class GpsrDemonstration(RobotDemonstration):
    """
    The HSR carries out the instructions of an operator in the kitchen environment.
    """

    plan_model: InstructionPlanner
    """
    Writes the plan for an instruction.
    """

    written_instructions: Iterable[str] | None = None
    """
    What the operator asks for, ``None`` to listen with :attr:`recognizer` instead.
    """

    recognizer: SpeechRecognizer | None = None
    """
    Hears the operator when there are no :attr:`written_instructions`.
    """

    speaker: Speaker | None = None
    """
    Says what the robot says out loud on this computer, ``None`` to only log it.
    """

    mapper_type: type[StepMapper] = StepMapper
    """
    Turns the steps of the plans into actions.
    """

    question: str = "What can I do for you?"
    """
    What the robot asks the operator before it listens.
    """

    robot_start: HomogeneousTransformationMatrix = field(
        default_factory=HomogeneousTransformationMatrix.from_xyz_rpy
    )
    """
    Where the HSR starts: in the kitchen, away from the operator.
    """

    operator_pose: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=4.63, y=-1.135, yaw=numpy.pi
        )
    )
    """
    Where the operator stands, with the x axis pointing where they look.
    """

    objects: dict[SurfaceName, list[SemanticAnnotationWithRootSpecification]] = field(
        default_factory=lambda: {
            SurfaceName.DESK: [
                SceneFile.CUP.object_specification(
                    annotation_type=Cup,
                    origin=HomogeneousTransformationMatrix.from_xyz_rpy(z=-0.08),
                )
            ],
            SurfaceName.COOKING_TABLE: [
                SceneFile.BOWL.object_specification(annotation_type=Bowl),
                SceneFile.MILK.object_specification(annotation_type=Milk),
                SceneFile.CEREAL.object_specification(annotation_type=Cereal),
            ],
        }
    )
    """
    The objects in the scene, by the name of the surface they are spread along.
    """

    used_robot: type[AbstractRobot] = HSRB
    """
    The robot of the demonstration.
    """

    ros_node_name: str = "suturo_gpsr_demo"
    """
    The name of the ROS node of this demonstration.
    """

    collision_avoidance: bool = True
    """
    Whether the motions of the robot keep clear of the furniture.
    """

    simulation_time_per_action: timedelta | None = timedelta(seconds=120)
    """
    Long enough for a drive from one end of the kitchen to the other, which is a single
    action.
    """

    # %% scene

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=KitchenEnvironment())

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            odometry_T_robot_start=self.robot_start,
        )

    @called_positionally
    def is_scene_populated(self, world: World) -> bool:
        return bool(world.get_semantic_annotations_by_type(Human))

    @called_positionally
    def populate_scene(self, world: World) -> None:
        """
        Differs from :meth:`RobotDemonstration.populate_scene` in placing
        :attr:`objects` across their surfaces and adding the operator.
        """
        self.spawn_objects(world=world)
        self.spawn_operator(world=world)

    def spawn_objects(self, *, world: World) -> None:
        """
        Spread the objects of each surface evenly along its longer side.

        :param world: The world to add the objects to.
        """
        for surface_name, specifications in self.objects.items():
            surface_box = (
                world.get_body_by_name(surface_name)
                .collision.as_bounding_box_collection_in_frame(world.root)
                .bounding_box()
            )
            middle = surface_box.center
            along_x = surface_box.scale.x > surface_box.scale.y
            span = surface_box.scale.x if along_x else surface_box.scale.y
            for index, specification in enumerate(specifications, start=1):
                placed = specification.spawn(world)
                object_box = placed.root.collision.as_bounding_box_collection_in_frame(
                    placed.root
                ).bounding_box()
                shift = (index / (len(specifications) + 1) - 0.5) * span
                placed.root.parent_connection.origin = (
                    HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=middle.x + (shift if along_x else 0.0),
                        y=middle.y + (0.0 if along_x else shift),
                        z=surface_box.max_z - object_box.min_z,
                        reference_frame=world.root,
                    )
                )

    def spawn_operator(self, *, world: World) -> None:
        """
        Merge the operator model into ``world`` at :attr:`operator_pose` and annotate it
        as :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.Human`.

        :param world: The world to add the operator to.
        """
        operator_world = URDFParser.from_file(
            str(SceneFile.HUMAN),
            path_resolver=SearchPathFileResolver(
                root_directories=[str(SceneFile.HUMAN.parent)]
            ),
        ).create_world()
        operator_root = operator_world.root
        world.merge_world(
            operator_world,
            root_connection=FixedConnection(
                parent=world.root,
                child=operator_root,
                parent_T_connection_expression=self.operator_pose,
            ),
        )
        with world.modify_world():
            world.add_semantic_annotation(Human(root=operator_root))

    def plan_transformations(self) -> list[PlanTransformation]:
        """
        :return: Plan transformations applied to every step executed by this
            demonstration.
        """
        return [
            GetReadyToDriveToPickUp(),
            LiftHandAboveSupportBeforePickUp(),
        ]

    @called_positionally
    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        return [
            RobotAccess(robot=robot),
            PlanRewriting(transformations=self.plan_transformations()),
        ]

    def acquire_world(self) -> World:
        """
        Differs from :meth:`RobotDemonstration.acquire_world` in ignoring collisions
        between the robot and floors or graspable objects.
        """
        world = super().acquire_world()
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        ignored_bodies = [
            annotation.root
            for annotation_type in (Floor, IsGraspable)
            for annotation in world.get_semantic_annotations_by_type(annotation_type)
        ]
        with world.modify_world():
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=robot.bodies_with_collision,
                    body_group_b=ignored_bodies,
                )
            )
        return world

    @called_positionally
    def build_statechart(self, context: StatechartContext) -> Statechart:
        return Statechart(context=context)

    # %% instructions

    @called_positionally
    def perform_plan(self, world: World) -> None:
        """
        Differs from :meth:`RobotDemonstration.perform_plan` in driving to the operator
        and carrying out written or spoken instructions step by step.
        """
        self.drive_to_operator(world=world)
        if self.recognizer is None:
            self.perform_instructions(
                instructions=self.written_instructions or (), world=world
            )
            return
        self.ask_for_instruction(world=world)
        with closing(self.recognizer.hear_utterances()) as transcripts:
            for heard in transcripts:
                with self.recognizer.microphone.mute():
                    self.perform_instructions(instructions=[heard.text], world=world)
                    self.drive_to_operator(world=world)
                    self.ask_for_instruction(world=world)

    def drive_to_operator(self, *, world: World) -> None:
        """
        Drive to the front of the operator from wherever the robot currently stands.

        :param world: The world to drive in.
        """
        self.perform_step(
            step=NavigateToPersonStep(person=PersonName.OPERATOR),
            mapper=self.create_mapper(world=world),
            world=world,
        )

    def ask_for_instruction(self, *, world: World) -> None:
        """
        Update recognizer hotwords for the current world and ask :attr:`question`.

        :param world: The world to read hotwords from and speak in.
        """
        mapper = self.create_mapper(world=world)
        self.recognizer.transcriber.hotwords = mapper.named_world.vocabulary
        self.perform_step(step=SayStep(text=self.question), mapper=mapper, world=world)
        logger.info("Listening")

    def create_mapper(self, *, world: World) -> StepMapper:
        """
        :param world: The world to map steps against.
        :return: A step mapper bound to the current state of ``world``.
        """
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        [operator] = world.get_semantic_annotations_by_type(Human)
        named_world = NamedWorld.from_world(
            world=world, world_identifier=self.ros_node_name
        )
        return self.mapper_type(
            named_world=named_world,
            robot=robot,
            operator=operator,
            location_identifier=named_world.snapshot.robot_location,
            speaker=self.speaker,
        )

    def perform_instructions(
        self, *, instructions: Iterable[str], world: World
    ) -> None:
        """
        Carry out all instructions in as few room visits as possible.

        :param instructions: What the operator asks for.
        :param world: The world to act in.
        """
        commands = [
            command
            for instruction in instructions
            for command in self.plan_commands(instruction=instruction, world=world)
        ]
        if not commands:
            return
        for room_visit in RoomVisitPlanner().transform_plan_by_rooms(commands):
            logger.info("Room visit: %s", room_visit.room.__name__)
            for stay in room_visit.steps:
                self.perform_stay(stay=stay, world=world)

    def plan_commands(self, *, instruction: str, world: World) -> list[Command]:
        """
        Plan ``instruction`` in the current world and refuse any unsupported command.

        :param instruction: The spoken or written operator instruction.
        :param world: The world to plan against.
        :return: Executable commands split into room stays.
        """
        logger.info("Instruction: %s", instruction)
        mapper = self.create_mapper(world=world)
        plan = self.build_instruction_plan(
            instruction=instruction, mapper=mapper, world=world
        )
        if plan is None:
            return []
        commands = []
        for command in plan.commands:
            unsupported = [
                step for step in command.steps if not mapper.is_supported(step=step)
            ]
            if unsupported:
                logger.warning(
                    "No action for: %s",
                    ", ".join(step.render_call() for step in unsupported),
                )
                self.refuse(reason=SayToken.CANNOT_DO, mapper=mapper, world=world)
                continue
            commands.append(
                mapper.split_by_room(command=command, instruction=instruction)
            )
            mapper = replace(
                mapper,
                location_identifier=mapper.find_locations(command=command)[-1],
            )
        return commands

    def build_instruction_plan(
        self, *, instruction: str, mapper: StepMapper, world: World
    ) -> InstructionPlan | None:
        """
        Query :attr:`plan_model`, collapsing consecutive duplicate steps.

        :param instruction: The operator instruction to plan.
        :param mapper: The mapper providing the world snapshot and refusal speech.
        :param world: The world to speak any refusal in.
        :return: The deduplicated plan, or ``None`` if planning failed.
        """
        conversation = self.plan_model.plan_instruction(
            instruction=instruction, snapshot=mapper.named_world.snapshot
        )
        if isinstance(conversation, PlanLanguageError):
            logger.warning("The plan model wrote no plan: %s", conversation)
            self.refuse(reason=SayToken.CANNOT_DO, mapper=mapper, world=world)
            return None
        # The plan model repeats a step many times when it does not understand.
        plan = InstructionPlan(
            commands=tuple(
                CommandPlan(steps=tuple(step for step, _ in groupby(command.steps)))
                for command in conversation.plan_turn.plan.commands
            )
        )
        logger.info("Plan:\n%s", plan.to_python_text())
        return plan

    def perform_stay(self, *, stay: StayInRoom, world: World) -> None:
        """
        Carry out the steps of ``stay``, stopping and refusing on the first failure.

        :param stay: The consecutive steps to run in one room.
        :param world: The world to act in.
        """
        mapper = stay.mapper
        for step in stay.plan_steps:
            if mapper.gave_up:
                return
            mapper.refresh(world=world, world_identifier=self.ros_node_name)
            refusal = mapper.find_refusal(step=step)
            if refusal is None and not self.perform_step(
                step=step, mapper=mapper, world=world
            ):
                refusal = SayToken.CANNOT_DO
            if refusal is not None:
                logger.warning("Gave up at: %s", step.render_call())
                mapper.gave_up = True
                self.refuse(reason=refusal, mapper=mapper, world=world)

    def refuse(self, *, reason: SayToken, mapper: StepMapper, world: World) -> None:
        """
        Tell the operator why the robot cannot carry out a command.

        :param reason: The refusal token to speak.
        :param mapper: The mapper producing the talk actions.
        :param world: The world to speak in.
        """
        self.perform_step(step=SayStep(text=reason), mapper=mapper, world=world)

    def perform_step(self, *, step: PlanStep, mapper: StepMapper, world: World) -> bool:
        """
        Carry out one step in a statechart created for the current world state.

        :param step: The plan step to execute.
        :param mapper: The mapper turning ``step`` into actions.
        :param world: The world to execute in.
        :return: Whether the step succeeded.
        """
        logger.info("Step: %s", step.render_call())
        with closing(self.create_executor(world)) as executor:
            statechart = Statechart(context=executor.context)
            statechart.add_node(
                node=Sequence(
                    nodes=mapper.create_actions(step=step, context=executor.context)
                )
            )
            executor.compile(statechart=statechart)
            outcome = executor.attempt()
        if not outcome.succeeded:
            logger.warning("The step failed: %s", outcome.failure)
        return outcome.succeeded


# %% running it


def resolve_plan_model(*, plan_model: InstructionPlanner | None) -> InstructionPlanner:
    """
    :param plan_model: Planner provided by the caller, or ``None`` to download the
        default model from :class:`PlanModelSource`.
    :return: The planner to use for the run.
    """
    if plan_model is not None:
        return plan_model
    return PlanModel(
        model_path=Path(
            hf_hub_download(
                repo_id=PlanModelSource.REPOSITORY,
                filename=PlanModelSource.FILENAME,
            )
        )
    )


def create_speech_recognizer(
    *, instructions: Iterable[str] | None, speech_threshold: float
) -> SpeechRecognizer | None:
    """
    :param instructions: Written instructions, or ``None`` to listen via microphone.
    :param speech_threshold: Voice activity threshold for the detector.
    :return: A configured :class:`SpeechRecognizer` when listening, otherwise ``None``.
    """
    if instructions is not None:
        return None
    return SpeechRecognizer(detector=SpeechDetector(speech_threshold=speech_threshold))


def parse_instructions(*, description: str | None) -> list[str] | None:
    """
    Parse optional written instructions from the command line.

    :param description: Help text shown by the argument parser.
    :return: The instructions passed on the command line, or ``None`` if none were
        given.
    """
    parser = ArgumentParser(description=description)
    parser.add_argument(
        CommandLineOption.INSTRUCTIONS,
        nargs="*",
        help="what the operator asks for; none to say it into the microphone",
    )
    return parser.parse_args().instructions or None


def main(
    instructions: Iterable[str] | None = None,
    plan_model: InstructionPlanner | None = None,
    speaks: bool = True,
    speech_threshold: float = 0.7,
) -> World:
    """
    Run the kinematic demonstration.

    :param instructions: Written instructions, or ``None`` to listen via microphone.
    :param plan_model: Planner to use, or ``None`` to download the default model.
    :param speaks: Whether the robot speaks out loud on this computer.
    :param speech_threshold: Voice activity threshold for the microphone detector.
    :return: The world after carrying out the instructions.
    """
    logging.getLogger().setLevel(logging.INFO)
    return GpsrDemonstration(
        plan_model=resolve_plan_model(plan_model=plan_model),
        written_instructions=instructions,
        recognizer=create_speech_recognizer(
            instructions=instructions, speech_threshold=speech_threshold
        ),
        speaker=Speaker() if speaks else None,
    ).run()


if __name__ == "__main__":
    main(instructions=parse_instructions(description=__doc__))
