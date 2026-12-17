"""
How the SUTURO GPSR demonstration turns the steps of a plan into what the HSR does.
"""

from __future__ import annotations

# %% imports
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
from typing_extensions import Any

from coraplex.robot_plans.task_definitions import Carry
from cramspeech.planning_core.plan_language import (
    InstructionPlan,
    PlanStep,
    SayToken,
)
from cramspeech.transcription import Transcript
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Point2
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cup,
    Human,
    Milk,
)
from semantic_digital_twin.world import World

pytestmark = pytest.mark.skipif(
    not HSRB.is_description_installed(),
    reason="The description of the HSR is not installed",
)


# %% the demonstration and its world
@pytest.fixture(scope="module")
def gpsr_demo() -> ModuleType:
    """
    The ``demo`` module of the SUTURO GPSR demonstration.
    """
    folder = Path(__file__).parents[2] / "coraplex" / "demos" / "suturo_gpsr_demo"
    specification = importlib.util.spec_from_file_location(
        "suturo_gpsr_demo", folder / "demo.py"
    )
    module = importlib.util.module_from_spec(specification)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        patch.setitem(sys.modules, specification.name, module)
        specification.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def demonstration(gpsr_demo: ModuleType) -> Any:
    """
    The demonstration, without a planner since no instruction is given.
    """
    return gpsr_demo.GpsrDemonstration(plan_model=None)


@pytest.fixture(scope="module")
def kitchen(demonstration: Any) -> World:
    """
    The kitchen with the objects, the operator and the HSR.
    """
    return demonstration.build_simulated_world()


@pytest.fixture
def mapper(demonstration: Any, kitchen: World) -> Any:
    """
    A mapper for a command that starts in the kitchen.
    """
    return demonstration.create_mapper(world=kitchen)


def read_steps(*calls: str) -> list[PlanStep]:
    """
    :param calls: The calls of one command.
    :return: The steps of the command.
    """
    [command] = InstructionPlan.read_python_text(text="\n".join(calls)).commands
    return list(command.steps)


# %% what the robot can do
@pytest.mark.parametrize(
    ("call", "is_supported"),
    [
        ('navigate(location="desk_1")', True),
        ('navigate(person="operator")', True),
        ('navigate(person="person")', False),
        ('count(object="cup")', True),
        ('count(person="person")', False),
        ('open(location="refrigerator_1")', False),
        ('follow(person="person")', False),
    ],
)
def test_only_steps_about_objects_and_the_operator_are_supported(
    mapper: Any, call: str, is_supported: bool
) -> None:
    [step] = read_steps(call)

    assert mapper.is_supported(step=step) == is_supported


def test_an_object_is_only_found_where_the_command_is(mapper: Any) -> None:
    """
    The milk stands on the cooking table and not on the desk.
    """
    find_at_desk = read_steps('navigate(location="desk_1")', 'find(object="milk")')[1]

    mapper.location_identifier = "desk_1"
    assert mapper.find_refusal(step=find_at_desk) == SayToken.NOT_FOUND

    mapper.location_identifier = "cooking_table_1"
    assert mapper.find_refusal(step=find_at_desk) is None


def test_an_empty_hand_gives_nothing(mapper: Any) -> None:
    [give] = read_steps('give(object="milk", person="operator")')

    assert mapper.held_object is None
    assert mapper.find_refusal(step=give) == SayToken.CANNOT_DO


# %% holding an object without attaching it
def test_a_held_object_fits_onto_the_furniture_the_plan_names(
    demonstration: Any, kitchen: World
) -> None:
    """
    The milk between the fingers counts as held although it hangs on no hand.
    """
    [robot] = kitchen.get_semantic_annotations_by_type(HSRB)
    [milk] = kitchen.get_semantic_annotations_by_type(Milk)
    [arm] = robot.all_arms
    stood_at = milk.root.parent_connection.origin
    milk.root.parent_connection.origin = kitchen.compute_forward_kinematics(
        kitchen.root, arm.end_effector.tool_frame
    )
    mapper = demonstration.create_mapper(world=kitchen)
    [place] = read_steps('place(object="milk", location="counter_top_1")')

    pose = mapper.choose_placing_pose(step=place)
    held_object = mapper.held_object
    milk.root.parent_connection.origin = stood_at

    assert held_object is milk
    counter_top = kitchen.get_body_by_name("counter_top")
    extent = counter_top.collision.as_bounding_box_collection_in_frame(
        kitchen.root
    ).bounding_box()
    assert extent.min_x < float(pose.x) < extent.max_x
    assert extent.min_y < float(pose.y) < extent.max_y


def test_what_the_robot_holds_does_not_block_the_floor_it_stands_on(
    mapper: Any, kitchen: World
) -> None:
    """
    The robot with the milk in its hand in front of the operator can drive off again.
    """
    [operator] = kitchen.get_semantic_annotations_by_type(Human)
    [milk] = kitchen.get_semantic_annotations_by_type(Milk)
    connections = [body.parent_connection for body in (mapper.robot.root, milk.root)]
    origins = [connection.origin for connection in connections]
    connections[0].origin = (
        operator.root.global_pose.homogeneous_matrix
        @ HomogeneousTransformationMatrix.from_xyz_rpy(x=mapper.operator_distance)
    )
    connections[1].origin = kitchen.compute_forward_kinematics(
        kitchen.root, mapper.arm.end_effector.tool_frame
    )
    standing_at = Point2.from_pose(mapper.robot.root.global_pose)
    floor = mapper.named_world.reader.find_room(item=operator).floor

    free_space = floor.navigable_space(
        robot=mapper.robot, margin=mapper.driving_clearance
    )
    for connection, origin in zip(connections, origins):
        connection.origin = origin

    assert free_space.is_free(point=standing_at)


# %% the rooms of a command
def test_a_command_holds_its_object_from_the_pick_up_to_the_giving(
    mapper: Any, kitchen: World
) -> None:
    """
    The cup is picked up in the living room and given in the kitchen, where the robot
    also starts.
    """
    [command] = InstructionPlan.read_python_text(
        text="\n".join(
            [
                'navigate(location="desk_1")',
                'find(object="cup")',
                'pick_up(object="cup")',
                'give(object="cup", person="operator")',
                'say(text="<time>")',
            ]
        )
    ).commands
    [cup] = kitchen.get_semantic_annotations_by_type(Cup)
    [operator] = kitchen.get_semantic_annotations_by_type(Human)

    split_command = mapper.split_by_room(command=command, instruction="Bring the cup.")

    find_room = mapper.named_world.reader.find_room
    at_the_desk, at_the_operator = split_command.steps
    assert at_the_desk.rooms == {type(find_room(item=cup))}
    assert at_the_operator.rooms == {type(find_room(item=operator))}
    [carry] = split_command.carries
    assert isinstance(carry, Carry)
    assert (carry.pick_up, carry.put_down) == (at_the_desk, at_the_operator)


# %% listening
@pytest.mark.parametrize(
    "heard, instructions",
    [
        (["{name}, bring me the milk."], ["bring me the milk."]),
        (["Hey {name}.", "Bring me the milk."], ["Bring me the milk."]),
        (
            ["{name}, find the cup.", "{name}, find the bowl."],
            ["find the cup.", "find the bowl."],
        ),
        (["See you at the meeting."], []),
        (
            ["See you later.", "{name}, find the cup.", "Where is the key?"],
            ["find the cup."],
        ),
    ],
)
def test_only_speech_addressed_to_the_robot_is_an_instruction(
    demonstration: Any, heard: list[str], instructions: list[str]
) -> None:
    """
    Other people in the room talk too, so only what follows the name of the robot
    counts.
    """
    transcripts = [
        Transcript(text=text.format(name=demonstration.robot_name)) for text in heard
    ]

    assert demonstration.collect_instructions(transcripts=transcripts) == instructions
