"""
The official GPSR and EGPSR commands, written about a world and turned into goals.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from collections import Counter
from dataclasses import replace
from itertools import product
from random import Random

import pytest
from cramspeech.plan_dataset.command_binder import (
    BoundCommand,
    ChoiceBalance,
    CommandBinder,
    CommandComposition,
    CommandRequirements,
    DrawnInstruction,
    InstructionDrawer,
    UtteranceStyle,
)
from cramspeech.plan_dataset.commands import (
    CommandCatalog,
    CommandFamily,
)
from cramspeech.plan_dataset.planner import (
    CommandVocabulary,
    AStarPlanner,
    CommandGoal,
    CompletedPlan,
    EntityFoundGoal,
    InstructionGoal,
    ObjectPlacedGoal,
    PersonEscortedGoal,
    PlanSequence,
    PlanVerifier,
    QuestionAskedGoal,
    RobotAtGoal,
    SpeechDeliveredGoal,
)
from cramspeech.plan_dataset.simulation import (
    ClothingColor,
    ClothingItem,
    FailureKind,
    GuestName,
    PersonGesture,
    PersonPosture,
    PersonState,
    Situation,
    SituationKind,
    SymbolicState,
)
from cramspeech.planning_core.plan_language import (
    AnswerQuestionStep,
    AskStep,
    CloseStep,
    CommandPlan,
    FindObjectStep,
    FindPersonStep,
    FollowStep,
    GiveStep,
    GuideStep,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    OpenStep,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanAction,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.planning_core.plan_response import (
    PlanReason,
    PlanResponse,
    PlanResult,
    RobotSituation,
)
from cramspeech.planning_core.world import (
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    RoomKind,
    RoomNode,
    WorldGraph,
)

from ..dataset.dataset_files import OfficialCommandFile


# %% states
@pytest.fixture
def command_state(command_world: WorldGraph) -> SymbolicState:
    """
    :return: The robot in the living room, the operator at the fridge, Angel waving at
        the desk, Jane on the sofa, Robin in the open kitchen, and Axel at the side
        table, who walks to the bedroom once met.
    """
    start = SymbolicState.from_world_graph(
        world_graph=command_world,
        robot_location="living_room_1",
        operator_location="fridge_1",
    )
    guests = (
        PersonState(
            name=GuestName.ANGEL,
            location_identifier="desk_1",
            posture=PersonPosture.STANDING,
            gesture=PersonGesture.WAVING,
            clothing_color=ClothingColor.RED,
            clothing_item=ClothingItem.JACKET,
        ),
        PersonState(
            name=GuestName.JANE,
            location_identifier="sofa_1",
            posture=PersonPosture.SITTING,
            clothing_color=ClothingColor.ORANGE,
            clothing_item=ClothingItem.COAT,
        ),
        PersonState(
            name=GuestName.ROBIN,
            location_identifier="kitchen_1",
            posture=PersonPosture.STANDING,
            gesture=PersonGesture.RAISING_RIGHT_ARM,
            clothing_color=ClothingColor.BLACK,
            clothing_item=ClothingItem.SWEATER,
        ),
        PersonState(
            name=GuestName.AXEL,
            location_identifier="side_table_1",
            posture=PersonPosture.STANDING,
            gesture=PersonGesture.POINTING_LEFT,
            clothing_color=ClothingColor.BLUE,
            clothing_item=ClothingItem.SHIRT,
            location_after_meeting="bedroom_1",
        ),
    )
    return replace(start, people=(*start.people, *guests))


# %% helpers
@pytest.fixture
def bind(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> Callable[..., list[BoundCommand]]:
    """
    :return: A function that binds a template path to the commands it yields under each
        of many random choices, in the command world and its state unless it is given
        others.
    """

    def bind_path(
        *,
        path: tuple[str, ...],
        state: SymbolicState = command_state,
        world_graph: WorldGraph = command_world,
        seed_count: int = 40,
    ) -> list[BoundCommand]:
        """
        :param path: A template path.
        :param state: The truth the commands describe.
        :param world_graph: The world the commands are about.
        :param seed_count: How many random choices to try.
        :return: The commands the path binds to under each choice that binds it.
        """
        commands = (
            CommandBinder(
                catalog=catalog,
                world_graph=world_graph,
                state=state,
                random_number_generator=Random(seed),
            ).bind_command(path=path)
            for seed in range(seed_count)
        )
        return [command for command in commands if command is not None]

    return bind_path


def allowed_identifiers(
    *, world_graph: WorldGraph, state: SymbolicState, command: BoundCommand
) -> frozenset[str]:
    """
    :param world_graph: A world.
    :param state: The truth of an episode.
    :param command: The command of the episode.
    :return: The rooms, the places, the objects the map shows, the operator, and the
        people the command names.
    """
    return frozenset(
        {
            PersonName.OPERATOR,
            *(room.identifier for room in world_graph.rooms),
            *(place.identifier for place in world_graph.places),
            *(
                location.object_identifier
                for location in state.believed_object_locations
            ),
            *(
                identifier
                for identifier in (state.held_object_identifier,)
                if identifier is not None
            ),
            *command.mentions.person_names,
        }
    )


def verified_plan(
    *,
    world_graph: WorldGraph,
    state: SymbolicState,
    command: BoundCommand,
) -> InstructionPlan:
    """
    :param world_graph: A world.
    :param state: The truth of an episode.
    :param command: The only command of the episode.
    :return: The plan A* finds under the belief, after the truth accepted it.
    """
    goal = InstructionGoal(commands=(command.goal,))
    identifiers = allowed_identifiers(
        world_graph=world_graph, state=state, command=command
    )
    plan = AStarPlanner(world_graph=world_graph).plan_instruction(
        goal=goal, state=state, allowed_identifiers=identifiers
    )
    assert PlanVerifier(world_graph=world_graph).verify_plan(
        plan_text=plan.to_python_text(),
        goal=goal,
        state=state,
        allowed_identifiers=identifiers,
    ) == CompletedPlan(
        step_count=len(plan.steps), reached_command_count=1, command_count=1
    )
    return plan


# %% templates
def test_template_paths_are_those_of_the_official_generator_and_egpsr_asks_for_each(
    catalog: CommandCatalog,
) -> None:
    """
    The command file completes the 22 templates with the 13 follow-ups exactly as the
    official generator does.

    A person who waits with a request asks for any GPSR command, and the floor holds one
    piece of trash.
    """
    official_paths = {
        tuple(path)
        for path in json.loads(OfficialCommandFile.GPSR_TEMPLATE_PATHS.read_text())
    }

    assert set(catalog.gpsr_paths) == official_paths
    assert len(catalog.gpsr_paths) == len(official_paths)
    assert catalog.egpsr_paths == (
        *(("personRequest", *path) for path in catalog.gpsr_paths),
        ("trashOnFloor",),
    )


# %% binding
@pytest.mark.parametrize(
    "path",
    CommandCatalog.from_resource().gpsr_paths
    + CommandCatalog.from_resource().egpsr_paths,
    ids=" ".join,
)
def test_every_path_binds_to_a_goal_that_its_plan_reaches(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
    path: tuple[str, ...],
) -> None:
    """
    Each path binds under some choice, its sentence has every slot filled, and the plan
    A* finds under the belief reaches the goal on the truth.
    """
    commands = bind(path=path)

    assert commands
    for command in commands:
        assert "{" not in command.sentence
        verified_plan(world_graph=command_world, state=command_state, command=command)


def test_people_are_bound_where_the_truth_puts_them(
    bind: Callable[..., list[BoundCommand]],
    command_state: SymbolicState,
) -> None:
    """
    A name with a room is only said of Robin, who stands in no furniture.

    Only Axel walks once met. The second location differs from the first. A search from
    a room finds Paris before Jane on the sofa, so Jane and Axel are never asked for.
    """
    crowded_state = replace(
        command_state,
        people=(
            *command_state.people,
            PersonState(
                name=GuestName.PARIS,
                location_identifier="living_room_1",
                posture=PersonPosture.STANDING,
            ),
        ),
    )
    named = bind(path=("meetPrsAtBeac", "followPrs"))
    (meeting, *_) = bind(path=("meetNameAtLocThenFindInRm",))
    two_locations = bind(path=("tellPrsInfoAtLocToPrsAtLoc",))
    in_room = bind(path=("tellPrsInfoInLoc",), state=crowded_state)

    assert {command.goal.stages for command in named} == {
        (
            (
                PersonEscortedGoal(
                    person_names=frozenset({GuestName.ROBIN}),
                    action=PlanAction.FOLLOW,
                ),
            ),
        )
    }
    assert meeting.sentence.startswith("meet Axel at the side table then ")
    assert meeting.sentence.endswith(" them in the bedroom")
    assert meeting.goal.stages == (
        (EntityFoundGoal(entity_identifiers=frozenset({GuestName.AXEL})),),
        (RobotAtGoal(target_identifiers=frozenset({GuestName.AXEL})),),
    )
    assert meeting.goal.assumed_people == (
        PersonState(
            name=GuestName.AXEL,
            location_identifier="side_table_1",
            location_after_meeting="bedroom_1",
        ),
    )
    assert {
        tuple(person.location_identifier for person in command.goal.assumed_people)
        for command in two_locations
    } == {("desk_1", "sofa_1"), ("sofa_1", "desk_1")}
    assert {
        person.location_identifier
        for command in in_room
        for person in command.goal.assumed_people
    } == {"bedroom_1", "desk_1", "living_room_1"}


def test_objects_and_texts_are_bound_by_what_the_truth_says(
    bind: Callable[..., list[BoundCommand]],
) -> None:
    """
    The bottle already in the trash is never the object to throw away.

    The result of finding a person out is never said as a literal text. An object takes
    *an* before a vowel and *a* before anything else.
    """
    thrown_away = bind(path=("findObjInRoom", "takeObj", "putObjInTrash"))
    telling = bind(path=("tellPrsInfoInLoc",))
    bringing = bind(path=("bringMeObjFromPlcmt",))

    assert {
        atom.object_identifiers
        for command in thrown_away
        for stage in command.goal.stages
        for atom in stage
        if isinstance(atom, ObjectPlacedGoal)
    } == {
        frozenset({"apple_1"}),
        frozenset({"knife_1"}),
        frozenset({"orange_1"}),
        frozenset({"cup_1"}),
        frozenset({"ball_1"}),
    }
    assert {command.goal.vocabulary.texts for command in telling} == {frozenset()}
    assert all(
        SayToken.RESULT in atom.texts
        for command in telling
        for stage in command.goal.stages
        for atom in stage
        if isinstance(atom, SpeechDeliveredGoal)
    )
    assert {
        command.sentence.split(" me ")[1].split(" from ")[0] for command in bringing
    } == {"an apple", "a knife", "an orange", "a cup", "a tomato"}


# %% household commands
@pytest.fixture
def holding_state(command_state: SymbolicState) -> SymbolicState:
    """
    :return: The state in which the robot holds the apple.
    """
    apple = command_state.object_places["apple_1"]
    return replace(
        command_state,
        held_object_identifier="apple_1",
        object_locations=command_state.object_locations - {apple},
        believed_object_locations=command_state.believed_object_locations - {apple},
    )


@pytest.fixture
def open_fridge_state(command_state: SymbolicState) -> SymbolicState:
    """
    :return: The state in which the fridge stands open and the map shows its contents.
    """
    return replace(
        command_state,
        open_containers=frozenset({"fridge_1"}),
        believed_object_locations=command_state.object_locations,
    )


@pytest.mark.parametrize(
    "path", CommandCatalog.from_resource().household_paths, ids=" ".join
)
def test_every_household_path_binds_to_a_goal_that_its_plan_reaches(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
    holding_state: SymbolicState,
    open_fridge_state: SymbolicState,
    path: tuple[str, ...],
) -> None:
    """
    Each household command binds in the world, and its A* plan reaches the goal on the
    truth, with the apple in the hand for the command that puts it down and the fridge
    open for the command that closes it.
    """
    state = {
        ("placeHeldObj",): holding_state,
        ("closeContainer",): open_fridge_state,
    }.get(path, command_state)
    commands = bind(path=path, state=state)

    assert commands
    for command in commands:
        assert "{" not in command.sentence
        verified_plan(world_graph=command_world, state=state, command=command)


@pytest.mark.parametrize("path", [("answerMyQuestion",), ("bringMeObj",)], ids=" ".join)
def test_plan_goes_to_the_operator_also_where_they_already_are(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
    path: tuple[str, ...],
) -> None:
    """
    Nothing the robot is told or shown says where the operator is, so the plan goes to
    them even if the robot happens to stand at the same place.
    """
    for operator_location in ("living_room_1", "side_table_1"):
        state = SymbolicState.from_world_graph(
            world_graph=command_world,
            robot_location=operator_location,
            operator_location=operator_location,
        ).hide_operator_location()
        for command in bind(path=path, state=state):
            assert (
                NavigateToPersonStep(person=PersonName.OPERATOR)
                in verified_plan(
                    world_graph=command_world, state=state, command=command
                ).steps
            )


def test_container_is_opened_before_the_object_that_goes_into_it_is_taken(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The one hand is full once the robot took the object, so the plan opens the container
    first and closes it last.
    """
    commands = bind(path=("putObjInContainer",))

    assert commands
    for command in commands:
        steps = verified_plan(
            world_graph=command_world, state=command_state, command=command
        ).steps
        assert [
            type(step)
            for step in steps
            if isinstance(step, (OpenStep, PickUpStep, PlaceStep, CloseStep))
        ] == [OpenStep, PickUpStep, PlaceStep, CloseStep]


def test_held_object_is_placed_by_its_word(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    holding_state: SymbolicState,
) -> None:
    """
    The plan names the held apple by its word, since no chat shows its identifier.
    """
    commands = bind(path=("placeHeldObj",), state=holding_state)
    assert commands
    for command in commands:
        plan = verified_plan(
            world_graph=command_world, state=holding_state, command=command
        )
        assert 'place(object="apple", ' in plan.to_python_text()


def test_robot_told_only_to_go_somewhere_drives_there(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The whole plan is one drive to the room or place the sentence names, which is never
    where the robot already stands.
    """
    state = replace(command_state, robot_location="kitchen_1")
    commands = bind(path=("goToPlace",), state=state)

    assert {RoomKind.BEDROOM, "desk"} <= {
        command.sentence.split(" the ")[1] for command in commands
    }
    for command in commands:
        [location] = command.mentions.location_identifiers
        assert verified_plan(
            world_graph=command_world, state=state, command=command
        ).steps == (NavigateToLocationStep(location=location),)


@pytest.mark.parametrize(
    ("uses_everyday_words", "articles"),
    [
        pytest.param(False, {"a", "an"}, id="official"),
        pytest.param(True, {"a", "an", "the"}, id="everyday"),
    ],
)
def test_everyday_words_also_name_an_object_to_fetch_with_the_definite_article(
    catalog: CommandCatalog,
    command_world: WorldGraph,
    command_state: SymbolicState,
    uses_everyday_words: bool,
    articles: set[str],
) -> None:
    """
    An object the robot has to fetch is *the* apple as well as *an* apple, so that *the*
    does not stand only for what the robot holds or cannot take.
    """
    sentences = [
        CommandBinder(
            catalog=catalog,
            world_graph=command_world,
            state=command_state,
            random_number_generator=Random(seed),
            uses_everyday_words=uses_everyday_words,
        )
        .bind_command(path=("bringMeObj",))
        .sentence
        for seed in range(40)
    ]

    assert {sentence.split(" me ")[1].split()[0] for sentence in sentences} == articles


def test_goal_that_already_holds_or_needs_the_hand_is_never_bound(
    bind: Callable[..., list[BoundCommand]],
    command_state: SymbolicState,
    open_fridge_state: SymbolicState,
    holding_state: SymbolicState,
) -> None:
    """
    A goal that holds from the start asks for nothing, so the open fridge is not opened
    again, the closed one is not closed, and no object is put down while the hand is
    empty.

    A plan cannot open a container, nor take another object, with a full hand.
    """
    for state, paths in (
        (open_fridge_state, [("openContainer",)]),
        (command_state, [("closeContainer",), ("placeHeldObj",)]),
        (
            holding_state,
            [
                ("openContainer",),
                ("bringMeObj",),
                ("findObjInRoom", "takeObj", "deliverObjToMe"),
                ("findObjInRoom", "takeObj", "putObjInTrash"),
                ("findObjInRoom", "takeObj", "placeObjOnPlcmt"),
            ],
        ),
    ):
        for path in paths:
            assert not bind(path=path, state=state)


def test_impossible_request_and_missing_object_are_answered_to_the_operator(
    bind: Callable[..., list[BoundCommand]],
    catalog: CommandCatalog,
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The robot goes to the operator and says it cannot do what it is asked for.

    No apple is left in the world, so a request for an apple ends with the robot telling
    the operator that it did not find one.
    """
    impossible = bind(path=("takeFurniture",))
    apple = command_state.object_places["apple_1"]
    state = replace(
        command_state,
        object_locations=command_state.object_locations - {apple},
        believed_object_locations=command_state.believed_object_locations - {apple},
    )
    command = CommandBinder(
        catalog=catalog,
        world_graph=command_world,
        state=state,
        random_number_generator=Random(0),
        situation=Situation(
            kind=SituationKind.UNFULFILLABLE_TARGET,
            state=state,
            changed_identifier="apple_1",
        ),
    ).bind_command(path=("bringMeObj",))

    assert impossible
    for impossible_command in impossible:
        assert verified_plan(
            world_graph=command_world, state=command_state, command=impossible_command
        ).steps == (
            NavigateToPersonStep(person=PersonName.OPERATOR),
            SayStep(text=SayToken.CANNOT_DO),
        )
    assert command.sentence.endswith(" me an apple")
    assert verified_plan(
        world_graph=command_world, state=state, command=command
    ).steps == (
        NavigateToPersonStep(person=PersonName.OPERATOR),
        SayStep(text=SayToken.NOT_FOUND),
    )


# %% searching and asking
def add_items(
    *, world_graph: WorldGraph, places: Sequence[PlaceNode], item: ObjectNode
) -> WorldGraph:
    """
    :param world_graph: A world.
    :param places: Further places.
    :param item: A further object.
    :return: The world with them.
    """
    return replace(
        world_graph,
        places=(*world_graph.places, *places),
        objects=(*world_graph.objects, item),
    )


def plan_attempts(
    *,
    catalog: CommandCatalog,
    world_graph: WorldGraph,
    state: SymbolicState,
    situation_kind: SituationKind,
    changed_identifier: str,
) -> PlanSequence:
    """
    :param catalog: The commands.
    :param world_graph: A world.
    :param state: The truth and the map of an episode.
    :param situation_kind: How the map differs from the truth.
    :param changed_identifier: The object the operator wants.
    :return: The plans for bringing the object to the operator.
    """
    binder = CommandBinder(
        catalog=catalog,
        world_graph=world_graph,
        state=state,
        random_number_generator=Random(0),
        situation=Situation(
            kind=situation_kind, state=state, changed_identifier=changed_identifier
        ),
    )
    command = binder.bind_command(path=("bringMeObj",))
    return AStarPlanner(world_graph=world_graph).plan_until_done(
        goal=InstructionGoal(commands=(command.goal,)),
        state=state,
        allowed_identifiers=binder.allowed_identifiers(goals=(command.goal,)),
        operator_answer=command.operator_answer,
    )


def fetch_steps(
    *, location: str, words: str, is_enclosed: bool = False
) -> tuple[PlanStep, ...]:
    """
    :param location: Where the robot looks.
    :param words: What it looks for.
    :param is_enclosed: Whether it has to open the location.
    :return: The steps that bring the object from there to the operator.
    """
    opening = (OpenStep(location=location),) if is_enclosed else ()
    closing = (CloseStep(location=location),) if is_enclosed else ()
    return (
        NavigateToLocationStep(location=location),
        *opening,
        FindObjectStep(item_name=words),
        PickUpStep(item_name=words),
        *closing,
        NavigateToPersonStep(person=PersonName.OPERATOR),
        GiveStep(item_name=words, person=PersonName.OPERATOR),
    )


def dressers() -> tuple[PlaceNode, ...]:
    """
    :return: Four dressers over the rooms of the command world.
    """
    return tuple(
        PlaceNode(
            identifier=f"dresser_{number}",
            label="dresser",
            room_identifier=room,
            capabilities=frozenset(
                {PlaceCapability.SUPPORTING_SURFACE, PlaceCapability.OPENABLE}
            ),
        )
        for number, room in enumerate(
            ("bedroom_1", "bedroom_1", "living_room_1", "living_room_1"), start=1
        )
    )


@pytest.mark.parametrize(
    ("label", "category", "place", "looked_in"),
    [
        ("yogurt", "food", "fridge_1", ["fridge_1"]),
        ("egg", "breakfast", "fridge_1", ["fridge_1"]),
        ("book", "publication", "dresser_1", ["dresser_1"]),
        (
            "book",
            "publication",
            "dresser_3",
            ["dresser_1", "dresser_2", "dresser_3"],
        ),
    ],
)
def test_hidden_object_is_looked_for_in_furniture_it_fits_in(
    catalog: CommandCatalog,
    command_world: WorldGraph,
    label: str,
    category: str,
    place: str,
    looked_in: list[str],
) -> None:
    """
    The robot looks for food in the fridge and for anything else in the other furniture
    that opens, one place per plan, closes what it opened, and stops where it finds the
    object.
    """
    world_graph = add_items(
        world_graph=command_world,
        places=dressers(),
        item=ObjectNode(
            identifier=f"{label}_1",
            label=label,
            category_labels=(category,),
            place_identifier=place,
            is_enclosed=True,
        ),
    )
    plans = plan_attempts(
        catalog=catalog,
        world_graph=world_graph,
        state=SymbolicState.from_world_graph(
            world_graph=world_graph,
            robot_location="living_room_1",
            operator_location="sofa_1",
        ),
        situation_kind=SituationKind.HIDDEN_OBJECT,
        changed_identifier=f"{label}_1",
    )

    expected_steps = [
        fetch_steps(location=location, words=label, is_enclosed=True)
        for location in looked_in
    ]
    assert plans.first_plan.steps == expected_steps[0]
    assert [follow_up.plan.steps for follow_up in plans.follow_ups] == [
        (CloseStep(location=searched), *steps)
        for searched, steps in zip(looked_in, expected_steps[1:])
    ]
    assert {
        (follow_up.response.result, follow_up.response.reasons)
        for follow_up in plans.follow_ups
    } == {
        (
            PlanResult.FAILED,
            (PlanReason(code=FailureKind.OBJECT_NOT_FOUND, about=location),),
        )
        for location in looked_in[:-1]
    }


@pytest.mark.parametrize("is_in_world", [True, False])
def test_robot_asks_after_it_looked_at_three_places(
    catalog: CommandCatalog, command_world: WorldGraph, is_in_world: bool
) -> None:
    """
    A book that is in none of the first three dressers is asked for.

    The robot takes it from the desk, as the operator says, or tells that it did not
    find it if the operator does not know either.
    """
    book = ObjectNode(identifier="book_1", label="book", place_identifier="desk_1")
    world_graph = add_items(world_graph=command_world, places=dressers(), item=book)
    full_state = SymbolicState.from_world_graph(
        world_graph=world_graph,
        robot_location="living_room_1",
        operator_location="fridge_1",
    )
    place = {full_state.object_places["book_1"]}
    plans = plan_attempts(
        catalog=catalog,
        world_graph=world_graph,
        state=replace(
            full_state,
            object_locations=full_state.object_locations
            - (frozenset() if is_in_world else place),
            believed_object_locations=full_state.believed_object_locations - place,
        ),
        situation_kind=(
            SituationKind.UNMAPPED_OBJECT
            if is_in_world
            else SituationKind.UNFULFILLABLE_TARGET
        ),
        changed_identifier="book_1",
    )

    *searches, asking, last = [
        plans.first_plan.steps,
        *(follow_up.plan.steps for follow_up in plans.follow_ups),
    ]
    assert [
        step.location
        for steps in searches
        for step in steps
        if isinstance(step, OpenStep)
    ] == ["dresser_1", "dresser_2", "dresser_3"]
    assert asking == (
        CloseStep(location="dresser_3"),
        NavigateToPersonStep(person=PersonName.OPERATOR),
        AskStep(person=PersonName.OPERATOR, text="Where is the book?"),
    )
    assert plans.follow_ups[-1].response == PlanResponse(
        result=PlanResult.ANSWERED,
        step=len(asking),
        situation=RobotSituation(
            robot_location="fridge_1", held_objects=(), open_containers=()
        ),
        answer="On the desk." if is_in_world else "I do not know.",
    )
    assert last == (
        fetch_steps(location="desk_1", words="book")
        if is_in_world
        else (SayStep(text=SayToken.NOT_FOUND),)
    )


def test_moved_object_is_first_looked_for_where_the_map_shows_it(
    catalog: CommandCatalog, command_world: WorldGraph
) -> None:
    """
    The orange lies on the side table and not on the desk of the map, so the robot looks
    on the desk and then asks, since no furniture that opens is worth a look.
    """
    full_state = SymbolicState.from_world_graph(
        world_graph=command_world,
        robot_location="living_room_1",
        operator_location="fridge_1",
    )
    mapped = full_state.object_places["orange_1"]
    state = replace(
        full_state,
        object_locations=full_state.object_locations - {mapped}
        | {replace(mapped, location_identifier="side_table_1")},
    )

    plans = plan_attempts(
        catalog=catalog,
        world_graph=command_world,
        state=state,
        situation_kind=SituationKind.STALE_OBJECT_LOCATION,
        changed_identifier="orange_1",
    )

    assert plans.first_plan.steps == fetch_steps(location="desk_1", words="orange")
    assert [follow_up.plan.steps for follow_up in plans.follow_ups] == [
        (
            NavigateToPersonStep(person=PersonName.OPERATOR),
            AskStep(person=PersonName.OPERATOR, text="Where is the orange?"),
        ),
        fetch_steps(location="side_table_1", words="orange"),
    ]


def test_robot_asks_which_object_only_if_the_sentence_means_a_certain_one(
    catalog: CommandCatalog, command_world: WorldGraph
) -> None:
    """
    With apples at two places, *the* apple may be either, so the robot asks which one,
    while any will do for *an* apple.
    """
    world_graph = add_items(
        world_graph=command_world,
        places=(),
        item=ObjectNode(identifier="apple_2", label="apple", place_identifier="desk_1"),
    )
    state = SymbolicState.from_world_graph(
        world_graph=world_graph,
        robot_location="living_room_1",
        operator_location="fridge_1",
    )
    commands = [
        CommandBinder(
            catalog=catalog,
            world_graph=world_graph,
            state=state,
            random_number_generator=Random(seed),
            uses_everyday_words=True,
        ).bind_command(path=("bringMeObj",))
        for seed in range(60)
    ]
    questions = {
        command.sentence.split(" me ")[1]: [
            atom.question
            for attempt in command.goal.earlier_attempts
            for stage in attempt.stages
            for atom in stage
        ]
        for command in commands
        if command.sentence.endswith(" apple")
    }

    assert questions == {
        "an apple": [],
        "the apple": ["Which apple do you mean?"],
    }


def test_robot_asks_where_to_put_something_away(
    bind: Callable[..., list[BoundCommand]], command_world: WorldGraph
) -> None:
    """
    The sentence names no place, so the operator has to, and the object goes there.

    Nobody puts a knife or a cup in the fridge.
    """
    places = command_world.places_by_identifier
    commands = bind(path=("putObjAway",))

    assert commands
    for command in commands:
        [asking] = command.goal.earlier_attempts
        [[asked]] = asking.stages
        [placed] = command.goal.stages[-1]
        [place] = placed.place_identifiers
        assert command.sentence.endswith(" away")
        assert asked.question == (
            f"Where should I put the {command.sentence.split()[-2]}?"
        )
        assert command.operator_answer.endswith(f" the {places[place].label}.")
        assert place != "fridge_1"


def test_furniture_label_repeated_in_the_house_is_spoken_with_its_room(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
) -> None:
    """
    With a cabinet in the kitchen and another in the bedroom, a sentence names them by
    their rooms, and never by the bare label.
    """
    surface = frozenset({PlaceCapability.SUPPORTING_SURFACE})
    world_graph = replace(
        command_world,
        places=(
            *command_world.places,
            PlaceNode(
                identifier="cabinet_1",
                label="cabinet",
                room_identifier="kitchen_1",
                capabilities=surface,
            ),
            PlaceNode(
                identifier="cabinet_2",
                label="cabinet",
                room_identifier="bedroom_1",
                capabilities=surface,
            ),
        ),
        objects=(
            *command_world.objects,
            ObjectNode(
                identifier="lemon_1", label="lemon", place_identifier="cabinet_1"
            ),
            ObjectNode(identifier="plum_1", label="plum", place_identifier="cabinet_2"),
        ),
    )
    state = SymbolicState.from_world_graph(
        world_graph=world_graph,
        robot_location="living_room_1",
        operator_location="fridge_1",
    )
    commands = bind(path=("bringMeObjFromPlcmt",), state=state, world_graph=world_graph)
    places = {
        command.sentence.split(" from the ")[1]
        for command in commands
        if "cabinet" in command.sentence
    }

    assert places == {"cabinet in the kitchen", "cabinet in the bedroom"}


def test_two_commands_of_one_instruction_assume_nothing_of_the_same_name(
    catalog: CommandCatalog,
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    With an empty map, every object and every described person is assumed, and no two
    assumptions of the commands that one binder writes share a name.
    """
    state = replace(command_state, believed_object_locations=frozenset())
    binder = CommandBinder(
        catalog=catalog,
        world_graph=command_world,
        state=state,
        random_number_generator=Random(0),
    )
    commands = [
        next(
            command
            for command in (binder.bind_command(path=path) for _ in range(50))
            if command is not None
        )
        for path in (
            ("findPrsInRoom", "followPrs"),
            ("bringMeObjFromPlcmt",),
            ("findPrsInRoom", "followPrs"),
            ("bringMeObjFromPlcmt",),
        )
    ]
    names = [
        *(
            person.name
            for command in commands
            for person in command.goal.assumed_people
        ),
        *(
            item.identifier
            for command in commands
            for item in command.goal.assumed_objects
        ),
    ]

    assert len(names) == 4
    assert len(set(names)) == len(names)


def test_object_the_map_shows_elsewhere_or_not_at_all_is_found_where_the_sentence_says(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The apple lies on the desk but the map still shows it on the side table, or does not
    show it at all, and a plan that follows the sentence still finds it on the desk.
    """
    apple = command_state.object_places["apple_1"]
    unmapped_state = replace(
        command_state,
        believed_object_locations=command_state.believed_object_locations - {apple},
    )
    stale_state = replace(
        command_state,
        object_locations=command_state.object_locations - {apple}
        | {replace(apple, location_identifier="desk_1")},
    )
    for state, path in product(
        (unmapped_state, stale_state),
        (("bringMeObjFromPlcmt",), ("takeObjFromPlcmt", "putObjInTrash")),
    ):
        commands = [
            command
            for command in bind(path=path, state=state)
            if " an apple from the " in command.sentence
        ]

        assert commands
        for command in commands:
            verified_plan(world_graph=command_world, state=state, command=command)


# %% composition
def test_composed_command_is_planned_as_one_and_reaches_both_goals(
    catalog: CommandCatalog,
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    Opening the fridge and answering the operator are merged, so that the plan has one
    command that does both, and a command of two stages has an order of its own.
    """
    binder = CommandBinder(
        catalog=catalog,
        world_graph=command_world,
        state=command_state,
        random_number_generator=Random(0),
    )
    opening = binder.bind_command(path=("openContainer",))
    answering = binder.bind_command(path=("answerMyQuestion",))
    meeting = next(
        command
        for command in (
            binder.bind_command(path=("meetNameAtLocThenFindInRm",)) for _ in range(50)
        )
        if command is not None
    )
    composed = opening.compose(second=answering)
    plan = verified_plan(
        world_graph=command_world, state=command_state, command=composed
    )

    assert len(plan.commands) == 1
    assert {OpenStep, AnswerQuestionStep} <= {type(step) for step in plan.steps}
    assert composed.sentence == f"{opening.sentence} and {answering.sentence}"
    assert (
        meeting.compose(
            second=answering, any_order_pattern=catalog.any_order_patterns[0]
        )
        is None
    )


def test_composed_command_with_a_drive_is_done_in_the_order_it_is_said(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    A robot told to go somewhere and answer the operator drives there first, and one
    told to answer and go there ends there.
    """
    going = next(
        command
        for command in bind(path=("goToPlace",))
        if command.mentions.location_identifiers == {"desk_1"}
    )
    answering = bind(path=("answerMyQuestion",))[0]
    drive = NavigateToLocationStep(location="desk_1")
    answer = (
        NavigateToPersonStep(person=PersonName.OPERATOR),
        AnswerQuestionStep(person=PersonName.OPERATOR),
    )

    for composed, steps in (
        (going.compose(second=answering), (drive, *answer)),
        (answering.compose(second=going), (*answer, drive)),
    ):
        assert (
            verified_plan(
                world_graph=command_world, state=command_state, command=composed
            ).steps
            == steps
        )


@pytest.fixture
def distant_errands(
    bind: Callable[..., list[BoundCommand]],
) -> tuple[BoundCommand, BoundCommand]:
    """
    :return: To take something to the operator, and to answer the question of the
        operator, which saves a drive if the robot does it in between.
    """
    fetching = bind(path=("bringMeObj",))[0]
    answering = bind(path=("answerMyQuestion",))[0]
    return answering, fetching


def test_first_command_is_finished_before_the_robot_starts_with_the_second(
    distant_errands: tuple[BoundCommand, BoundCommand],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The plan of two commands in the spoken order is the shortest plan of the first, and
    then the shortest of the second from there.
    """
    answering, fetching = distant_errands
    alone = verified_plan(
        world_graph=command_world, state=command_state, command=answering
    )
    composed = verified_plan(
        world_graph=command_world,
        state=command_state,
        command=answering.compose(second=fetching),
    )

    assert composed.steps[: len(alone.steps)] == alone.steps
    assert isinstance(composed.steps[-1], GiveStep)


def test_commands_without_an_order_are_interleaved_where_that_is_shorter(
    distant_errands: tuple[BoundCommand, BoundCommand],
    catalog: CommandCatalog,
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The sentence says that the order does not matter, so the robot drives to the
    operator only once.
    """
    answering, fetching = distant_errands
    [pattern, *_] = catalog.any_order_patterns
    composed = answering.compose(second=fetching, any_order_pattern=pattern)
    plan = verified_plan(
        world_graph=command_world, state=command_state, command=composed
    )
    ordered_length = len(
        verified_plan(
            world_graph=command_world,
            state=command_state,
            command=answering.compose(second=fetching),
        ).steps
    )

    assert composed.sentence == pattern.format(
        first=answering.sentence, second=fetching.sentence
    )
    assert len(plan.steps) < ordered_length


def test_plan_in_the_wrong_order_does_not_reach_the_goal(
    distant_errands: tuple[BoundCommand, BoundCommand],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The plan does what the sentence asks for, but the second command first.
    """
    answering, fetching = distant_errands

    for first, second in ((answering, fetching), (fetching, answering)):
        swapped = verified_plan(
            world_graph=command_world,
            state=command_state,
            command=second.compose(second=first),
        )
        report = PlanVerifier(world_graph=command_world).verify_plan(
            plan_text=swapped.to_python_text(),
            goal=InstructionGoal(commands=(first.compose(second=second).goal,)),
            state=command_state,
            allowed_identifiers=allowed_identifiers(
                world_graph=command_world, state=command_state, command=first
            ),
        )

        assert not report.is_goal_reached


def test_order_is_not_left_open_where_one_deed_would_do_for_both(
    bind: Callable[..., list[BoundCommand]],
    catalog: CommandCatalog,
) -> None:
    """
    Two counts have one result to tell each, which the robot could mistake for one.
    """
    counting = bind(path=("countPrsInRoom",))[0]
    [pattern, *_] = catalog.any_order_patterns

    assert counting.compose(second=counting, any_order_pattern=pattern) is None


def test_result_is_said_again_for_a_later_command(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    Two counts may give the same number, and the operator hears it for each of them.
    """
    counting = bind(path=("countPrsInRoom",))[0]
    goal = InstructionGoal(commands=(counting.goal, counting.goal))
    identifiers = allowed_identifiers(
        world_graph=command_world, state=command_state, command=counting
    )

    plan = AStarPlanner(world_graph=command_world).plan_instruction(
        goal=goal, state=command_state, allowed_identifiers=identifiers
    )
    report = PlanVerifier(world_graph=command_world).verify_plan(
        plan_text=plan.to_python_text(),
        goal=goal,
        state=command_state,
        allowed_identifiers=identifiers,
    )

    assert [
        sum(isinstance(step, SayStep) for step in command.steps)
        for command in plan.commands
    ] == [1, 1]
    assert report.is_goal_reached


def test_command_that_is_already_done_has_no_plan(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    An instruction that asks for the same drive twice leaves nothing to do for the
    second.
    """
    going = bind(path=("goToPlace",))[0]

    assert (
        AStarPlanner(world_graph=command_world).plan_instruction(
            goal=InstructionGoal(commands=(going.goal, going.goal)),
            state=command_state,
            allowed_identifiers=allowed_identifiers(
                world_graph=command_world, state=command_state, command=going
            ),
        )
        is None
    )


def test_part_that_an_earlier_command_finished_leaves_the_instruction_without_a_plan(
    distant_errands: tuple[BoundCommand, BoundCommand],
    catalog: CommandCatalog,
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The operator has the object already when the second command asks for it again, and
    the question that is left does not make up for that.
    """
    answering, fetching = distant_errands
    [pattern, *_] = catalog.any_order_patterns
    again = answering.compose(second=fetching, any_order_pattern=pattern)

    assert (
        AStarPlanner(world_graph=command_world).plan_instruction(
            goal=InstructionGoal(commands=(fetching.goal, again.goal)),
            state=command_state,
            allowed_identifiers=allowed_identifiers(
                world_graph=command_world, state=command_state, command=again
            ),
        )
        is None
    )


# %% containers and rooms of one kind
def test_object_in_a_closed_container_is_taken_between_opening_and_closing_it(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The tomato inside the closed fridge is named by a take command, and its plan opens
    the fridge, finds and takes the tomato, and closes the fridge again.
    """
    commands = [
        command
        for command in bind(path=("takeObjFromPlcmt", "deliverObjToMe"), seed_count=200)
        if "tomato" in command.sentence
    ]

    assert commands
    step_types = [
        type(step)
        for step in verified_plan(
            world_graph=command_world, state=command_state, command=commands[0]
        ).steps
    ]
    opened = step_types.index(OpenStep)
    assert step_types[opened + 1 : opened + 3] == [FindObjectStep, PickUpStep]
    assert step_types[opened + 3] is CloseStep


@pytest.fixture
def two_bedroom_world() -> WorldGraph:
    """
    :return: Two bedrooms with an apple each and a book only in the second one.
    """
    surface = frozenset({PlaceCapability.SUPPORTING_SURFACE})
    return WorldGraph(
        world_identifier="two_bedrooms",
        source_digest="",
        rooms=(
            RoomNode(identifier="bedroom_1", kind=RoomKind.BEDROOM),
            RoomNode(identifier="bedroom_2", kind=RoomKind.BEDROOM),
        ),
        places=(
            PlaceNode(
                identifier="desk_1",
                label="desk",
                room_identifier="bedroom_1",
                capabilities=surface,
            ),
            PlaceNode(
                identifier="shelf_1",
                label="shelf",
                room_identifier="bedroom_2",
                capabilities=surface,
            ),
        ),
        objects=(
            ObjectNode(identifier="apple_1", label="apple", place_identifier="desk_1"),
            ObjectNode(identifier="apple_2", label="apple", place_identifier="shelf_1"),
            ObjectNode(identifier="book_1", label="book", place_identifier="shelf_1"),
        ),
    )


def test_room_of_a_repeated_kind_is_named_only_where_the_object_resolves_it(
    bind: Callable[..., list[BoundCommand]],
    two_bedroom_world: WorldGraph,
) -> None:
    """
    Of two bedrooms, the sentence names "the bedroom" only for the book, which one of
    them holds, never for the apple that both hold.
    """
    state = SymbolicState.from_world_graph(
        world_graph=two_bedroom_world,
        robot_location="bedroom_1",
        operator_location="bedroom_1",
    )
    commands = bind(
        path=("findObjInRoom", "takeObj", "deliverObjToMe"),
        state=state,
        world_graph=two_bedroom_world,
        seed_count=100,
    )

    assert commands
    for command in commands:
        assert "book" in command.sentence
        verified_plan(world_graph=two_bedroom_world, state=state, command=command)


def test_room_of_a_repeated_kind_is_not_named_if_the_map_does_not_show_which_one(
    bind: Callable[..., list[BoundCommand]],
    two_bedroom_world: WorldGraph,
) -> None:
    """
    No answer about the map tells in which of two bedrooms the book is, where the map
    does not show the book or shows it in the wrong one.
    """
    state = SymbolicState.from_world_graph(
        world_graph=two_bedroom_world,
        robot_location="bedroom_1",
        operator_location="bedroom_1",
    )
    book = state.object_places["book_1"]
    other_locations = state.believed_object_locations - {book}

    for believed_object_locations in (
        other_locations,
        other_locations | {replace(book, location_identifier="desk_1")},
    ):
        assert not bind(
            path=("findObjInRoom", "takeObj", "deliverObjToMe"),
            state=replace(state, believed_object_locations=believed_object_locations),
            world_graph=two_bedroom_world,
            seed_count=100,
        )


# %% situations
def test_no_drawn_situation_tells_the_robot_where_the_operator_is(
    catalog: CommandCatalog, command_world: WorldGraph
) -> None:
    """
    The operator really is at a room or place, where the robot does not believe them.
    """
    drawer = InstructionDrawer(catalog=catalog, random_number_generator=Random(0))
    locations = {
        location.identifier
        for location in (*command_world.rooms, *command_world.places)
    }

    for _ in range(10):
        state = drawer.draw_situation(
            world_graph=command_world, is_query_free=False
        ).state
        operator = state.people_by_name[PersonName.OPERATOR]
        believed_operator = state.believed_people_by_name[PersonName.OPERATOR]
        assert operator.location_identifier in locations
        assert believed_operator.location_identifier not in locations


# %% balance
def test_balance_ranks_the_choice_furthest_below_its_share_first() -> None:
    """
    Of three choices that want half, three tenths and a fifth, the second is furthest
    below its share after the counts 5, 1 and 1, and the third is next.
    """
    balance = ChoiceBalance(
        shares={"first": 0.5, "second": 0.3, "third": 0.2},
    )
    for choice, count in (("first", 5), ("second", 1), ("third", 1)):
        for _ in range(count):
            balance.record_choice(choice=choice)

    assert balance.rank_choices(random_number_generator=Random(0)) == [
        "second",
        "third",
        "first",
    ]


def test_drawer_splits_family_shares_over_paths_and_counts_only_kept_instructions(
    catalog: CommandCatalog,
    command_world: WorldGraph,
) -> None:
    """
    The EGPSR paths take part in the draw, and each family splits its share evenly over
    its paths.

    A draw that the dataset may still throw away, such as a repeated sentence, leaves
    the balances alone, so that only kept instructions steer the next draws.
    """
    family_shares = {
        CommandFamily.GPSR: 0.5,
        CommandFamily.EGPSR: 0.3,
        CommandFamily.HOUSEHOLD: 0.2,
    }
    drawer = InstructionDrawer(
        catalog=catalog,
        random_number_generator=Random(0),
        family_shares=family_shares,
    )
    drawn_instruction = next(
        drawn
        for drawn in (drawer.draw(world_graph=command_world) for _ in range(20))
        if drawn is not None
    )

    for family, share in family_shares.items():
        paths = catalog.paths_by_family[family]
        assert {drawer.path_balance.shares[path] for path in paths} == {
            share / len(paths)
        }
    assert drawer.situation_balance.counts == Counter()
    drawer.record_kept_instruction(drawn_instruction=drawn_instruction)
    assert drawer.situation_balance.counts == Counter(
        {drawn_instruction.situation_kind: 1}
    )
    assert drawer.path_balance.counts == Counter(drawn_instruction.command_paths)


# %% styles
@pytest.mark.parametrize(
    ("style", "request_pattern", "written"),
    [
        (UtteranceStyle.OFFICIAL, None, "go to the kitchen, then find an apple"),
        (
            UtteranceStyle.POLITE,
            "Could you {command}, please?",
            "Could you go to the kitchen, then find an apple, please?",
        ),
        (UtteranceStyle.TRANSCRIBED, None, "go to the kitchen then find an apple"),
        (
            UtteranceStyle.TRANSCRIBED,
            "Could you {command}, please?",
            "could you go to the kitchen then find an apple please",
        ),
        (UtteranceStyle.WHISPER, None, "Go to the kitchen, then find an apple."),
        (
            UtteranceStyle.WHISPER,
            "Could you {command}, please?",
            "Could you go to the kitchen, then find an apple, please?",
        ),
    ],
)
def test_styles_write_the_sentence_as_the_operator_says_it(
    style: UtteranceStyle, request_pattern: str | None, written: str
) -> None:
    """
    The official style leaves the sentence, the polite and every wrapped style put it in
    the request pattern, the transcribed style has no capitals and no punctuation, and
    the Whisper style starts with a capital and ends with a full stop.
    """
    assert (
        style.write(
            sentence="go to the kitchen, then find an apple",
            request_pattern=request_pattern,
        )
        == written
    )


# %% drawing
def draw_instructions(
    *, drawer: InstructionDrawer, world_graph: WorldGraph, count: int
) -> list[DrawnInstruction]:
    """
    :param drawer: Draws the instructions.
    :param world_graph: The world the instructions are about.
    :param count: How many instructions to keep.
    :return: The first instructions the drawer draws, each recorded as kept.
    """
    instructions: list[DrawnInstruction] = []
    while len(instructions) < count:
        drawn_instruction = drawer.draw(world_graph=world_graph)
        if drawn_instruction is not None:
            drawer.record_kept_instruction(drawn_instruction=drawn_instruction)
            instructions.append(drawn_instruction)
    return instructions


def test_stream_yields_only_instructions_the_truth_accepts(
    catalog: CommandCatalog,
    command_world: WorldGraph,
) -> None:
    """
    Every drawn instruction has plans that together reach the goal of each of its
    commands.
    """
    drawer = InstructionDrawer(catalog=catalog, random_number_generator=Random(0))
    instructions = draw_instructions(drawer=drawer, world_graph=command_world, count=30)

    assert len(instructions) == 30
    for instruction in instructions:
        execution = instruction.start_execution(world_graph=command_world)
        for plan in instruction.plans:
            execution.run_plan(
                plan=plan, allowed_identifiers=instruction.allowed_identifiers
            )
        assert execution.report() == CompletedPlan(
            step_count=instruction.step_count,
            reached_command_count=len(instruction.goal.commands),
            command_count=len(instruction.goal.commands),
        )


def test_instruction_without_a_query_names_nothing_but_the_operator(
    catalog: CommandCatalog,
    command_world: WorldGraph,
) -> None:
    """
    When the draw wants no query, no command names a room, a place, an object or a
    person, so the plan only speaks to the operator.
    """
    drawer = InstructionDrawer(
        catalog=catalog,
        random_number_generator=Random(0),
        query_free_share=1.0,
    )
    instructions = [
        instruction
        for instruction in draw_instructions(
            drawer=drawer, world_graph=command_world, count=20
        )
        if not instruction.needs_world_query
    ]
    world_identifiers = {
        *(room.identifier for room in command_world.rooms),
        *(place.identifier for place in command_world.places),
        *(item.identifier for item in command_world.objects),
    }

    assert instructions
    for instruction in instructions:
        assert not any(
            identifier in instruction.plan.to_python_text()
            for identifier in world_identifiers
        )


def test_rejected_instructions_without_a_query_do_not_stop_the_stream(
    catalog: CommandCatalog,
    command_world: WorldGraph,
) -> None:
    """
    Few sentences need no query, so another split may have taken them all.

    The drawer still draws instructions that need one, although none of the former is
    ever kept.
    """
    drawer = InstructionDrawer(catalog=catalog, random_number_generator=Random(0))
    kept_count = 0
    for _ in range(60):
        instruction = drawer.draw(world_graph=command_world)
        if instruction is not None and instruction.needs_world_query:
            drawer.record_kept_instruction(drawn_instruction=instruction)
            kept_count += 1

    assert kept_count > 10


def test_instruction_names_the_object_its_situation_changed_and_a_lone_command_stays_alone(
    catalog: CommandCatalog,
    command_world: WorldGraph,
) -> None:
    """
    A query-free instruction is on a clean map, a command that stands alone is the only
    command and never in the polite style, and a situation that changed an object or a
    container is named by the first command.
    """
    drawer = InstructionDrawer(catalog=catalog, random_number_generator=Random(0))
    instructions = draw_instructions(drawer=drawer, world_graph=command_world, count=30)

    assert {instruction.situation_kind for instruction in instructions} == set(
        SituationKind
    )
    for instruction in instructions:
        if instruction.situation_kind in (
            SituationKind.ROBOT_HOLDING_OBJECT,
            SituationKind.UNFULFILLABLE_TARGET,
        ):
            assert instruction.command_mentions[0].object_names
        if not instruction.needs_world_query:
            assert instruction.situation_kind is SituationKind.CLEAN_MAP
        if "their request is" in instruction.sentence:
            assert len(instruction.command_paths) == 1
            assert instruction.style is not UtteranceStyle.POLITE


def test_robot_puts_down_what_is_in_the_way_before_it_takes_something_else(
    catalog: CommandCatalog,
    command_world: WorldGraph,
) -> None:
    """
    With an object in the hand that the instruction does not mention, the plan puts
    exactly that object on an open surface, so neither into the trash nor into the hand
    of a person, before it picks up another one.
    """
    drawer = InstructionDrawer(
        catalog=catalog, random_number_generator=Random(0), query_free_share=0.0
    )
    drawer.situation_balance = ChoiceBalance(shares={SituationKind.OCCUPIED_HAND: 1.0})

    for instruction in draw_instructions(
        drawer=drawer, world_graph=command_world, count=10
    ):
        held_identifier = instruction.state.held_object_identifier
        hand_steps = [
            step
            for plan in instruction.plans
            for step in plan.steps
            if isinstance(step, (PlaceStep, GiveStep, PickUpStep))
        ]
        assert held_identifier not in instruction.command_mentions[0].object_names
        assert isinstance(hand_steps[0], PlaceStep)
        assert hand_steps[0].item_name == held_identifier
        assert command_world.places_by_identifier[
            hand_steps[0].location
        ].has_open_surface
        assert isinstance(hand_steps[1], PickUpStep)


ASKING_GOAL = CommandGoal(stages=((QuestionAskedGoal(question="Where is the cup?"),),))


@pytest.mark.parametrize(
    ("requirements", "command_changes", "is_accepted"),
    [
        ({}, {}, True),
        ({"allows_stand_alone": False}, {"stands_alone": True}, False),
        (
            {"is_single_attempt": True},
            {"goal": replace(ASKING_GOAL, earlier_attempts=(ASKING_GOAL,))},
            False,
        ),
        ({"is_single_attempt": True}, {}, True),
        ({"allows_stand_alone": True}, {"stands_alone": True}, True),
        (
            {"required_mentions": frozenset({"fridge_1", "apple"})},
            {
                "mentions": CommandVocabulary(
                    location_identifiers=frozenset({"fridge_1"})
                )
            },
            True,
        ),
        (
            {"required_mentions": frozenset({"fridge_1", "apple"})},
            {"mentions": CommandVocabulary(object_names=frozenset({"apple"}))},
            True,
        ),
        (
            {"required_mentions": frozenset({"fridge_1", "apple"})},
            {"mentions": CommandVocabulary(object_names=frozenset({"cup"}))},
            False,
        ),
    ],
)
def test_requirements_accept_a_command_that_stands_alone_and_mentions_what_they_require(
    bind: Callable[..., list[BoundCommand]],
    requirements: dict,
    command_changes: dict,
    is_accepted: bool,
) -> None:
    """
    A command that stands alone is accepted only where one may, and a command is
    accepted where one of the required identifiers or names is among the places or
    objects it mentions.
    """
    command = replace(bind(path=("tellMeTalk",))[0], **command_changes)

    assert (
        CommandRequirements(
            **{
                "used_paths": frozenset(),
                "is_single_stage": False,
                "is_query_free": False,
                "allows_stand_alone": True,
                "required_mentions": frozenset(),
            }
            | requirements
        ).accepts(command=command)
        == is_accepted
    )


def test_only_styles_other_than_official_use_everyday_words(
    catalog: CommandCatalog,
    command_world: WorldGraph,
) -> None:
    """
    No official sentence holds a word or topic that only the everyday lists have, while
    the other styles use some of them.
    """
    official_words = {word for words in catalog.words.values() for word in words} | set(
        catalog.talk
    )
    everyday_phrases = {
        phrase
        for phrase in (
            *(word for words in catalog.everyday_words.values() for word in words),
            *catalog.everyday_talk,
        )
        if phrase not in official_words
    }
    sentences = {}
    for style in UtteranceStyle:
        drawer = InstructionDrawer(catalog=catalog, random_number_generator=Random(0))
        drawer.style_balance = ChoiceBalance(shares={style: 1.0})
        sentences[style] = [
            instruction.sentence.casefold()
            for instruction in draw_instructions(
                drawer=drawer, world_graph=command_world, count=12
            )
        ]

    def uses_everyday_phrase(sentence: str) -> bool:
        """
        :param sentence: A sentence in lower case.
        :return: Whether it holds a phrase that only the everyday lists have.
        """
        return any(
            re.search(rf"\b{re.escape(phrase)}\b", sentence)
            for phrase in everyday_phrases
        )

    assert not any(map(uses_everyday_phrase, sentences[UtteranceStyle.OFFICIAL]))
    for style in set(UtteranceStyle) - {UtteranceStyle.OFFICIAL}:
        assert any(map(uses_everyday_phrase, sentences[style]))


# %% fidelity to the sentence
def binding(*, commands: list[BoundCommand], mentions: frozenset[str]) -> BoundCommand:
    """
    :param commands: The commands a path binds to.
    :param mentions: The people the command has to name.
    :return: The first such command.
    """
    return next(
        command for command in commands if command.mentions.person_names == mentions
    )


@pytest.mark.parametrize(
    ("followup", "last_step_type"),
    [
        ("followPrs", FollowStep),
        ("followPrsToRoom", FollowStep),
        ("guidePrsToBeacon", GuideStep),
        ("talkInfo", SayStep),
    ],
)
def test_person_is_greeted_before_what_the_sentence_asks_for_next(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
    followup: str,
    last_step_type: type[PlanStep],
) -> None:
    """
    A plan greets first, whatever the robot does with the person after that.
    """
    commands = bind(path=("greetNameInRm", followup))

    assert commands
    for command in commands:
        *_, greeting, last_step = verified_plan(
            world_graph=command_world, state=command_state, command=command
        ).steps
        assert greeting == SayStep(text=SayToken.GREETING)
        assert type(last_step) is last_step_type


def test_plan_that_greets_too_late_does_not_reach_the_goal(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The verdict on the steps of a right plan in the wrong order is that the command is
    not done.
    """
    command = bind(path=("greetNameInRm", "followPrs"))[0]
    plan = verified_plan(
        world_graph=command_world, state=command_state, command=command
    )
    *arrival, greeting, following = plan.steps
    late_plan = InstructionPlan(
        commands=(CommandPlan(steps=(*arrival, following, greeting)),)
    )

    report = PlanVerifier(world_graph=command_world).verify_plan(
        plan_text=late_plan.to_python_text(),
        goal=InstructionGoal(commands=(command.goal,)),
        state=command_state,
        allowed_identifiers=allowed_identifiers(
            world_graph=command_world, state=command_state, command=command
        ),
    )

    assert report == CompletedPlan(
        step_count=len(plan.steps), reached_command_count=0, command_count=1
    )


def test_described_person_is_looked_for_even_if_the_sentence_also_names_them(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    Robin is the person raising their right arm, which only the truth knows, so a plan
    that talks to Robin still looks for the person it has to guide.
    """
    description = "person raising their right arm"
    telling = binding(
        commands=bind(path=("meetPrsAtBeac", "talkInfo")),
        mentions=frozenset({GuestName.ROBIN}),
    )
    guiding = binding(
        commands=bind(path=("findPrsInRoom", "guidePrsToBeacon"), seed_count=200),
        mentions=frozenset({description}),
    )

    steps = verified_plan(
        world_graph=command_world,
        state=command_state,
        command=telling.compose(second=guiding),
    ).steps

    assert FindPersonStep(person=description) in steps
    assert [step.person for step in steps if isinstance(step, GuideStep)] == [
        description
    ]


def test_order_is_not_left_open_where_the_same_words_fit_the_people_of_both(
    bind: Callable[..., list[BoundCommand]],
    catalog: CommandCatalog,
) -> None:
    """
    A search for just any person would also find the person the other command describes,
    while a name fits only one person.
    """
    asking = bind(path=("tellPrsInfoInLoc",))[0]
    describing = bind(path=("findPrsInRoom", "followPrs"))[0]
    meeting = binding(
        commands=bind(path=("meetPrsAtBeac", "followPrs")),
        mentions=frozenset({GuestName.ROBIN}),
    )

    answering = bind(path=("answerMyQuestion",))[0]
    [pattern, *_] = catalog.any_order_patterns

    assert describing.compose(second=asking, any_order_pattern=pattern) is None
    assert asking.compose(second=describing, any_order_pattern=pattern) is None
    assert meeting.compose(second=answering, any_order_pattern=pattern) is not None


def test_described_person_of_a_later_command_is_looked_for_again(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The robot stands beside Robin after the first command, and still looks for the
    person the second command describes before it speaks to them.
    """
    description = "person raising their right arm"
    meeting = binding(
        commands=bind(path=("greetNameInRm", "followPrs")),
        mentions=frozenset({GuestName.ROBIN}),
    )
    telling = binding(
        commands=bind(path=("findPrsInRoom", "talkInfo"), seed_count=200),
        mentions=frozenset({description}),
    )

    plan = AStarPlanner(world_graph=command_world).plan_instruction(
        goal=InstructionGoal(commands=(meeting.goal, telling.goal)),
        state=command_state,
        allowed_identifiers=allowed_identifiers(
            world_graph=command_world, state=command_state, command=telling
        )
        | meeting.mentions.person_names,
    )

    assert FindPersonStep(person=description) in plan.commands[1].steps


def test_nobody_is_escorted_to_a_place_the_sentence_does_not_send_them_to(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    Following Jane to where the object goes, or the operator to where the robot counts,
    would save a step, but nobody asked for it.
    """
    following = binding(
        commands=bind(path=("goToLoc", "meetName", "followPrs")),
        mentions=frozenset({GuestName.JANE}),
    )
    counting = bind(path=("countPrsInRoom",))[0]
    fetching = bind(path=("takeObjFromPlcmt", "putObjInTrash"))[0]

    for errand in (counting, fetching):
        steps = verified_plan(
            world_graph=command_world,
            state=command_state,
            command=errand.compose(second=following),
        ).steps
        assert [step for step in steps if isinstance(step, FollowStep)] == [
            FollowStep(person=GuestName.JANE, destination=None)
        ]


def test_robot_drives_again_after_it_followed_someone_without_a_destination(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The robot follows Robin out of the kitchen to wherever Robin goes, so it first
    drives back to the kitchen to count the people there.
    """
    following = binding(
        commands=bind(path=("meetPrsAtBeac", "followPrs")),
        mentions=frozenset({GuestName.ROBIN}),
    )
    counting = next(
        command
        for command in bind(path=("countPrsInRoom",))
        if command.mentions.location_identifiers == {"kitchen_1"}
    )

    plan = AStarPlanner(world_graph=command_world).plan_instruction(
        goal=InstructionGoal(commands=(following.goal, counting.goal)),
        state=command_state,
        allowed_identifiers=allowed_identifiers(
            world_graph=command_world, state=command_state, command=following
        ),
    )

    assert plan.commands[0].steps[-1] == FollowStep(
        person=GuestName.ROBIN, destination=None
    )
    assert plan.commands[1].steps[0] == NavigateToLocationStep(location="kitchen_1")


def test_drawn_plans_name_everyone_the_sentence_names(
    catalog: CommandCatalog,
    command_world: WorldGraph,
) -> None:
    """
    Every person an instruction mentions occurs in its plan, also where two commands are
    merged.
    """
    drawer = InstructionDrawer(
        catalog=catalog,
        random_number_generator=Random(1),
        composition_shares={
            composition: 1 / len(CommandComposition)
            for composition in CommandComposition
        },
    )
    instructions = draw_instructions(drawer=drawer, world_graph=command_world, count=60)

    for instruction in instructions:
        plan_text = "\n".join(plan.to_python_text() for plan in instruction.plans)
        assert all(
            f'"{name}"' in plan_text
            for goal in instruction.goal.commands
            for part in goal.parts
            for name in part.vocabulary.person_names
        )
