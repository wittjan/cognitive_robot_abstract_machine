"""
What the plan model makes of a map and a spoken instruction: the prompt its language
model reads, the grammar that model writes under, and the plan it makes of the text it
wrote.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import llama_cpp
import pytest
from cramspeech.inference.plan_model import GrammarRuleName, PlanGrammar, PlanModel
from cramspeech.plan_dataset.formatting import (
    ChatMarkerToken,
    ChatMessage,
    ChatRole,
    SingleTurnMapPromptFormatter,
)
from cramspeech.plan_dataset.generator import GeneratedEpisode
from cramspeech.plan_dataset.plan_language import (
    CloseStep,
    CommandPlan,
    CountObjectsStep,
    FindObjectStep,
    FindPersonStep,
    GiveStep,
    GuideStep,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    OpenStep,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.plan_dataset.procthor_source import MeshlessProcthorWorldSource
from cramspeech.plan_dataset.scene import GeneralPurposeServiceRobotScene
from cramspeech.plan_dataset.state import EpisodeContext, SituationKind
from cramspeech.plan_dataset.templates import UtteranceStyle
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.semantic_annotations.semantic_annotations import Room
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)

from ..dataset.language_model_stand_ins import LanguageModelWritingText


# %% robots in worlds
@dataclass(frozen=True, kw_only=True)
class RobotInWorld:
    """
    A world with a robot standing in one of its rooms, and the context read from it.
    """

    world: World
    """
    The world the robot stands in.
    """

    room_identifier: str
    """
    The identifier of the room the robot stands in.
    """

    context: EpisodeContext
    """
    The context of an instruction given now.
    """


def add_robot(
    *,
    world: World,
    parent: KinematicStructureEntity,
    parent_T_robot: HomogeneousTransformationMatrix | None = None,
) -> Body:
    """
    :param world: The world to add the robot to.
    :param parent: The body the robot is fixed to.
    :param parent_T_robot: Where the robot stands relative to that body.
    :return: The root body of the robot.
    """
    robot_root = Body(name=PrefixedName("robot"))
    with world.modify_world():
        world.add_connection(
            FixedConnection.create_with_dofs(
                world=world,
                parent=parent,
                child=robot_root,
                parent_T_connection_expression=parent_T_robot,
            )
        )
    return robot_root


@pytest.fixture
def robot_in_house(
    house_sources: list[MeshlessProcthorWorldSource],
) -> RobotInWorld:
    """
    The robot on the floor of the last room of the first fixture house, whose floors
    have no shape to stand over.
    """
    world = house_sources[0].create_world()
    scene = GeneralPurposeServiceRobotScene.from_world(world=world)
    room = scene.rooms[-1]
    room_annotation = scene.semantic_annotations[room.identifier]
    assert isinstance(room_annotation, Room)
    robot_root = add_robot(world=world, parent=room_annotation.floor.root)
    return RobotInWorld(
        world=world,
        room_identifier=room.identifier,
        context=EpisodeContext.from_world(world=world, robot_root=robot_root),
    )


@pytest.fixture
def robot_in_kitchen() -> RobotInWorld:
    """
    The robot fixed to the root of the kitchen environment, over the floor of its last
    room.
    """
    world = KitchenEnvironment().create_world()
    scene = GeneralPurposeServiceRobotScene.from_world(world=world)
    room = scene.rooms[-1]
    room_annotation = scene.semantic_annotations[room.identifier]
    assert isinstance(room_annotation, Room) and world.root is not None
    floor = room_annotation.floor
    robot_root = add_robot(
        world=world,
        parent=world.root,
        parent_T_robot=world.compute_forward_kinematics(world.root, floor.root),
    )
    return RobotInWorld(
        world=world,
        room_identifier=room.identifier,
        context=EpisodeContext.from_world(world=world, robot_root=robot_root),
    )


@pytest.fixture(params=["robot_in_house", "robot_in_kitchen"])
def robot_in_any_world(request: pytest.FixtureRequest) -> RobotInWorld:
    """
    The robot in each world, once standing on a floor and once over one.
    """
    return request.getfixturevalue(request.param)


def plan_model_writing(*, language_model: LanguageModelWritingText) -> PlanModel:
    """
    :param language_model: The stand-in that writes the model's text.
    :return: A plan model whose language model is the stand-in.
    """
    plan_model = PlanModel(model_path=Path("trained_plan_model.gguf"))
    plan_model.language_model = language_model
    return plan_model


def assert_names_world_annotations(
    *, robot_in_world: RobotInWorld, map_identifiers: tuple[str, ...]
) -> None:
    """
    Assert that each identifier stands for an annotation of the world itself, not for a
    copy of one.
    """
    scene_annotations = robot_in_world.context.scene.semantic_annotations
    for identifier in map_identifiers:
        assert any(
            scene_annotations[identifier] is world_annotation
            for world_annotation in robot_in_world.world.semantic_annotations
        )


# %% context of a world
def test_the_context_of_a_world_starts_in_the_robots_room(
    robot_in_any_world: RobotInWorld,
) -> None:
    """
    The robot and the operator start in the room the robot stands in, with an empty hand
    and every container closed, on a clean map.
    """
    context = robot_in_any_world.context
    room_identifier = robot_in_any_world.room_identifier

    assert context.map_state.robot_location == room_identifier
    assert [(person.name, person.location) for person in context.map_state.people] == [
        (PersonName.OPERATOR, room_identifier)
    ]
    assert context.map_state.held_object is None
    assert context.map_state.open_containers == frozenset()
    assert context.situation is SituationKind.CLEAN_MAP


def test_the_map_of_a_world_hides_what_closed_containers_hold(
    robot_in_house: RobotInWorld,
) -> None:
    """
    Every object of the world is where the truth says, and the map shows all of them but
    the ones inside openable furniture.
    """
    scene = robot_in_house.context.scene
    truth_locations = {
        scene_object.identifier: scene_object.place_identifier
        for scene_object in scene.objects
    }
    hidden = {
        identifier
        for identifier, place_identifier in truth_locations.items()
        if place_identifier in scene.openable_place_identifiers
    }

    assert hidden
    assert robot_in_house.context.truth_state.object_locations == truth_locations
    assert set(robot_in_house.context.map_state.object_locations) == (
        set(truth_locations) - hidden
    )


# %% prompt
def test_the_model_reads_the_prompt_it_was_trained_on(
    robot_in_house: RobotInWorld,
) -> None:
    """
    The prompt is the training chat of the same map and instruction up to the plan, so
    the model continues it exactly where it learned to write the plan.
    """
    context = robot_in_house.context
    instruction = "Come to me."
    plan = InstructionPlan(
        commands=(
            CommandPlan(steps=(NavigateToPersonStep(person_name=PersonName.OPERATOR),)),
        )
    )
    language_model = LanguageModelWritingText(text=plan.to_python_text())
    formatter = SingleTurnMapPromptFormatter()
    training_chat = formatter.format_episode(
        episode=GeneratedEpisode(
            context=context,
            command_kinds=(),
            utterance_style=UtteranceStyle.OFFICIAL,
            instruction=instruction,
            plan=plan,
            goals=(),
            referenced_entity_identifiers=frozenset(),
        )
    )

    plan_model_writing(language_model=language_model).write_plan(
        instruction=instruction, context=context
    )

    [prompt] = language_model.prompts
    assert prompt.startswith(
        ChatMessage(
            role=ChatRole.SYSTEM, content=formatter.system_prompt
        ).to_chatml_text()
    )
    assert (
        f"{prompt}{plan.to_python_text()}{ChatMarkerToken.END}\n"
        == training_chat.to_chatml_text()
    )


# %% plans
def test_a_plan_on_a_house_names_annotations_of_the_world(
    robot_in_house: RobotInWorld,
) -> None:
    """
    The plan the model writes on a house parses into steps whose map identifiers stand
    for the annotations of the world, while objects named by spoken words stand for
    none.
    """
    context = robot_in_house.context
    scene = context.scene
    furniture_identifiers = {place.identifier for place in scene.furniture}
    scene_object = next(
        scene_object
        for scene_object in context.visible_objects
        if scene_object.place_identifier in furniture_identifiers
    )
    container = next(
        place
        for place in scene.furniture
        if place.identifier in scene.openable_place_identifiers
    )
    plan = InstructionPlan(
        commands=(
            CommandPlan(
                steps=(
                    NavigateToLocationStep(location_name=scene_object.place_identifier),
                    PickUpStep(object_name=scene_object.identifier),
                    NavigateToLocationStep(location_name=container.identifier),
                    OpenStep(location_name=container.identifier),
                    PlaceStep(
                        object_name=scene_object.identifier,
                        location_name=container.identifier,
                    ),
                    CloseStep(location_name=container.identifier),
                )
            ),
            CommandPlan(
                steps=(
                    NavigateToLocationStep(
                        location_name=robot_in_house.room_identifier
                    ),
                    CountObjectsStep(object_name="cups"),
                    FindObjectStep(object_name="cup"),
                    PickUpStep(object_name="cup"),
                    NavigateToPersonStep(person_name=PersonName.OPERATOR),
                    GiveStep(object_name="cup", person_name=PersonName.OPERATOR),
                    SayStep(text=SayToken.RESULT),
                )
            ),
        )
    )
    plan_model = plan_model_writing(
        language_model=LanguageModelWritingText(text=plan.to_python_text())
    )

    written_plan = plan_model.write_plan(
        instruction="Put the object into the container, then count the cups and "
        "bring me one.",
        context=context,
    )

    assert written_plan == plan
    assert_names_world_annotations(
        robot_in_world=robot_in_house,
        map_identifiers=(
            scene_object.place_identifier,
            scene_object.identifier,
            container.identifier,
            robot_in_house.room_identifier,
        ),
    )
    assert not {"cup", "cups"} & set(scene.semantic_annotations)


def test_a_plan_on_the_kitchen_environment_names_annotations_of_the_world(
    robot_in_kitchen: RobotInWorld,
) -> None:
    """
    The plan the model writes on the kitchen environment, which has no objects, parses
    into steps whose locations and destinations stand for the annotations of the world.
    """
    scene = robot_in_kitchen.context.scene
    container = next(
        place
        for place in scene.furniture
        if place.identifier in scene.openable_place_identifiers
    )
    table = next(
        place
        for place in scene.furniture
        if place.identifier in scene.supporting_surface_place_identifiers
        and place.identifier not in scene.openable_place_identifiers
    )
    plan = InstructionPlan(
        commands=(
            CommandPlan(
                steps=(
                    NavigateToLocationStep(location_name=container.identifier),
                    OpenStep(location_name=container.identifier),
                    FindObjectStep(object_name="milk"),
                    PickUpStep(object_name="milk"),
                    CloseStep(location_name=container.identifier),
                    NavigateToPersonStep(person_name=PersonName.OPERATOR),
                    GiveStep(object_name="milk", person_name=PersonName.OPERATOR),
                )
            ),
            CommandPlan(
                steps=(
                    NavigateToLocationStep(
                        location_name=robot_in_kitchen.room_identifier
                    ),
                    FindPersonStep(person_descriptor="Charlie"),
                    GuideStep(person_name="Charlie", destination=table.identifier),
                    SayStep(text="Here is the table."),
                )
            ),
        )
    )
    plan_model = plan_model_writing(
        language_model=LanguageModelWritingText(text=plan.to_python_text())
    )

    written_plan = plan_model.write_plan(
        instruction="Bring me the milk, then guide Charlie to the table.",
        context=robot_in_kitchen.context,
    )

    assert written_plan == plan
    assert_names_world_annotations(
        robot_in_world=robot_in_kitchen,
        map_identifiers=(
            container.identifier,
            table.identifier,
            robot_in_kitchen.room_identifier,
        ),
    )
    assert not {"milk", "Charlie"} & set(scene.semantic_annotations)


# %% grammar
def compiles_in_llama_cpp(*, grammar_text: str) -> bool:
    """
    :param grammar_text: A grammar in the GBNF format of llama.cpp.
    :return: Whether llama.cpp parses it into a grammar that starts at its root rule.
    """
    sampler = llama_cpp.llama_sampler_init_grammar(
        None, grammar_text.encode(), GrammarRuleName.ROOT.encode()
    )
    if not sampler:
        return False
    llama_cpp.llama_sampler_free(sampler)
    return True


@pytest.fixture
def plan_grammar() -> PlanGrammar:
    """
    The grammar of a map with a kitchen, a living room and their furniture.
    """
    return PlanGrammar(
        location_identifiers=frozenset(
            {"kitchen_1", "living_room_1", "fridge_1", "dining_table_1", "floor_1"}
        )
    )


def test_the_plan_grammar_compiles_in_llama_cpp(plan_grammar: PlanGrammar) -> None:
    """
    llama.cpp parses the grammar, and the check rejects a grammar that names a rule it
    never defines.
    """
    assert compiles_in_llama_cpp(grammar_text=plan_grammar.to_gbnf_text())
    assert not compiles_in_llama_cpp(
        grammar_text=f"{GrammarRuleName.ROOT} ::= {GrammarRuleName.COMMAND}"
    )


def test_the_plan_grammar_writes_every_step_of_the_plan_language(
    plan_grammar: PlanGrammar,
) -> None:
    """
    Every step the plan language parses opens a call the grammar writes.
    """
    grammar_text = plan_grammar.to_gbnf_text()

    for action, first_keyword in PlanStep.parse_table:
        assert json.dumps(f"{action}({first_keyword}=") in grammar_text


def test_the_plan_grammar_allows_only_map_identifiers_as_locations(
    plan_grammar: PlanGrammar,
) -> None:
    """
    A location or a destination is exactly one of the identifiers of the map, quoted as
    the plan text quotes it.
    """
    [location_rule] = [
        line
        for line in plan_grammar.to_gbnf_text().splitlines()
        if line.startswith(f"{GrammarRuleName.LOCATION_IDENTIFIER} ::= ")
    ]
    alternatives = location_rule.removeprefix(
        f"{GrammarRuleName.LOCATION_IDENTIFIER} ::= "
    ).split(" | ")

    assert {
        json.loads(json.loads(alternative)) for alternative in alternatives
    } == plan_grammar.location_identifiers


def test_the_model_writes_under_the_grammar_of_the_map(
    robot_in_kitchen: RobotInWorld,
) -> None:
    """
    The language model gets the grammar whose locations are the map's identifiers.
    """
    context = robot_in_kitchen.context
    plan = InstructionPlan(
        commands=(CommandPlan(steps=(SayStep(text=SayToken.GREETING),)),)
    )
    language_model = LanguageModelWritingText(text=plan.to_python_text())

    plan_model_writing(language_model=language_model).write_plan(
        instruction="Say hello.", context=context
    )

    [settings] = language_model.completion_settings
    assert (
        settings["grammar"]._grammar
        == PlanGrammar(
            location_identifiers=context.scene.location_identifiers
        ).to_gbnf_text()
    )
