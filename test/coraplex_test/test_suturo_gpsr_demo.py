"""
How the SUTURO GPSR demonstration turns the steps of a plan into what the HSR does.
"""

from __future__ import annotations

# %% imports
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from types import ModuleType

import pytest
from typing_extensions import Any, Iterator

from coraplex.robot_plans.actions.composite.searching import (
    SearchRoomAction,
    SearchSurfaceAction,
)
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndPickUpAction,
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.core.container import CloseAction
from coraplex.robot_plans.actions.core.navigation import PathPlanningNavigateAction
from coraplex.robot_plans.task_definitions import Carry
from cramph.context import StatechartContext
from cramspeech.planning_core.plan_language import (
    InstructionPlan,
    PlanStep,
    SayToken,
)
from cramspeech.speech_recognizer import SpeechRecognizer
from cramspeech.transcription import Transcript
from krrood.entity_query_language.query.match import Match
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Point2
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cup,
    Fridge,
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
        ('open(location="refrigerator_1")', True),
        ('close(location="refrigerator_1")', True),
        ('follow(person="person")', False),
    ],
)
def test_only_steps_about_objects_furniture_and_the_operator_are_supported(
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

    pose = mapper.choose_placing_pose(location_identifier=place.location)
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


# %% doors
@pytest.fixture
def holding_mapper(gpsr_demo: ModuleType) -> Any:
    """
    A mapper in a kitchen of its own, where the robot holds the milk.
    """
    demonstration = gpsr_demo.GpsrDemonstration(plan_model=None)
    world = demonstration.build_simulated_world()
    [robot] = world.get_semantic_annotations_by_type(HSRB)
    [milk] = world.get_semantic_annotations_by_type(Milk)
    tool_frame = robot.all_arms[0].end_effector.tool_frame
    with world.modify_world():
        world.move_branch(milk.root, tool_frame)
    milk.root.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
        reference_frame=tool_frame
    )
    return demonstration.create_mapper(world=world)


@pytest.mark.parametrize(
    ("location", "has_to_open"), [("refrigerator_1", True), ("counter_top_1", False)]
)
def test_only_closed_furniture_is_opened_before_something_goes_inside(
    holding_mapper: Any, location: str, has_to_open: bool
) -> None:
    """
    The plan model leaves out opening the fridge, so the mapper has to notice.
    """
    [place] = read_steps(f'place(object="milk", location="{location}")')

    assert holding_mapper.has_to_open(step=place) == has_to_open


def test_an_open_door_is_not_opened_again(mapper: Any, kitchen: World) -> None:
    [fridge] = kitchen.get_semantic_annotations_by_type(Fridge)
    [door] = fridge.doors
    identifier = "refrigerator_1"
    assert mapper.named_world.is_closed(identifier=identifier)

    joint = door.movable_joint
    joint.position = joint.dof.limits.upper.position
    is_closed = mapper.named_world.is_closed(identifier=identifier)
    joint.position = joint.dof.limits.lower.position

    assert not is_closed


def test_the_hand_is_emptied_for_a_door_and_filled_again_afterwards(
    holding_mapper: Any,
) -> None:
    """
    The same object is put down before the actions on the door and picked up after them.
    """
    context = StatechartContext(world=holding_mapper.robot.root._world)
    on_the_door = [holding_mapper.create_parking()]

    put_down, _, door_action, pick_up, _ = holding_mapper.create_with_free_hand(
        actions=on_the_door, identifier="refrigerator_1", context=context
    )

    assert put_down._type_ is MoveAndPlaceAction
    assert [door_action] == on_the_door
    assert pick_up._type_ is MoveAndPickUpAction


def test_what_the_robot_holds_needs_no_search(holding_mapper: Any) -> None:
    [find] = read_steps('find(object="milk")')

    assert holding_mapper.choose_object(step=find) is holding_mapper.held_object


def test_surface_search_restricts_detection_to_its_room(
    mapper: Any, kitchen: World
) -> None:
    """
    Finding an object on a surface passes its enclosing room to
    :class:`SearchSurfaceAction` via :attr:`SearchSurfaceAction.detection_room`.
    """
    [find] = read_steps('find(object="milk")')
    mapper.location_identifier = "cooking_table_1"
    context = StatechartContext(world=kitchen)

    actions = mapper.create_actions(step=find, context=context)

    search = actions[-1]
    assert isinstance(search, SearchSurfaceAction)
    assert search.detection_room is mapper.named_world.get_room(
        identifier="cooking_table_1"
    )


def test_counting_objects_in_a_room_searches_the_room(
    mapper: Any, kitchen: World
) -> None:
    """
    Counting objects in a room emits a :class:`SearchRoomAction` for that room and
    records the number of matches in the mapper result.
    """
    [count] = read_steps('count(object="object")')
    mapper.location_identifier = "bedroom_1"
    context = StatechartContext(world=kitchen)

    actions = mapper.create_actions(step=count, context=context)

    search = actions[-1]
    assert isinstance(search, SearchRoomAction)
    assert search.room is mapper.named_world.get_room(identifier="bedroom_1")
    assert mapper.result == "3"


def test_closing_open_furniture_navigates_to_it_before_closing(
    mapper: Any, kitchen: World
) -> None:
    """
    When a door joint is already open, the mapper schedules
    :class:`PathPlanningNavigateAction` ahead of :class:`CloseAction`.
    """
    [fridge] = kitchen.get_semantic_annotations_by_type(Fridge)
    [door] = fridge.doors
    joint = door.movable_joint
    joint.position = joint.dof.limits.upper.position
    [close] = read_steps('close(location="refrigerator_1")')
    context = StatechartContext(world=kitchen)

    actions = mapper.create_actions(step=close, context=context)
    joint.position = joint.dof.limits.lower.position

    navigation_index = next(
        index
        for index, action in enumerate(actions)
        if isinstance(action, PathPlanningNavigateAction)
    )
    close_index = next(
        index
        for index, action in enumerate(actions)
        if isinstance(action, Match) and action._type_ is CloseAction
    )
    assert navigation_index < close_index


# %% listening
@dataclass(kw_only=True)
class StoredSpeech(SpeechRecognizer):
    """
    Hears stored sentences instead of a microphone.
    """

    sentences: list[str]
    """
    What is said, in order.
    """

    def hear_utterances(
        self, *, stop_requested: Event | None = None
    ) -> Iterator[Transcript]:
        for sentence in self.sentences:
            yield Transcript(text=sentence)


def test_every_sentence_is_an_instruction_the_robot_carries_out_with_a_muted_microphone(
    demonstration: Any, kitchen: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentences = ["Find the cup.", "Bring me the milk."]
    recognizer = StoredSpeech(sentences=sentences)
    microphone = recognizer.microphone
    performed = []
    open_mute_counts = []

    def record_instructions(*, instructions: list[str], world: World) -> None:
        """
        Keep the instructions and how many mutes are open.
        """
        performed.extend(instructions)
        open_mute_counts.append(
            microphone.begun_mute_count - microphone.ended_mute_count
        )

    monkeypatch.setattr(demonstration, "recognizer", recognizer)
    monkeypatch.setattr(demonstration, "perform_step", lambda **_: True)
    monkeypatch.setattr(demonstration, "perform_instructions", record_instructions)

    demonstration.perform_plan(kitchen)

    assert performed == sentences
    assert open_mute_counts == [1, 1]
    assert microphone.begun_mute_count == microphone.ended_mute_count
