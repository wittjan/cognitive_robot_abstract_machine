"""
The check of a plan against the map, before the robot moves.
"""

from __future__ import annotations

import pytest
from cramspeech.plan_dataset.commands import CommandCatalog
from cramspeech.plan_dataset.dataset import DatasetSplit, EpisodeGenerator
from cramspeech.plan_dataset.plan_check import PlanChecker
from cramspeech.plan_dataset.simulation import FailureKind, GuestName, SymbolicState
from cramspeech.planning_core.plan_language import (
    AskStep,
    CommandPlan,
    FindObjectStep,
    FindPersonStep,
    GiveStep,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    OpenStep,
    PersonName,
    PickUpStep,
    PlanStep,
    SayStep,
)
from cramspeech.planning_core.plan_response import (
    PlanReason,
    PlanResponse,
    PlanResult,
)
from cramspeech.planning_core.world import WorldGraph


# %% answers
@pytest.mark.parametrize(
    ("steps", "expected_response"),
    [
        (
            (
                NavigateToLocationStep(location="side_table_1"),
                FindObjectStep(item_name="apple"),
                PickUpStep(item_name="apple"),
            ),
            PlanResponse(result=PlanResult.POSSIBLE),
        ),
        (
            (
                NavigateToLocationStep(location="side_table_1"),
                PickUpStep(item_name="apple"),
            ),
            PlanResponse(
                result=PlanResult.NOT_POSSIBLE,
                step=2,
                reasons=(
                    PlanReason(code=FailureKind.OBJECT_NOT_DISCOVERED, about="apple"),
                ),
            ),
        ),
        (
            (
                NavigateToLocationStep(location="side_table_1"),
                FindObjectStep(item_name="apple"),
                PickUpStep(item_name="apple"),
                NavigateToLocationStep(location="fridge_1"),
                OpenStep(location="fridge_1"),
            ),
            PlanResponse(
                result=PlanResult.NOT_POSSIBLE,
                step=5,
                reasons=(PlanReason(code=FailureKind.HAND_NOT_EMPTY, about="apple_1"),),
            ),
        ),
        (
            (
                NavigateToLocationStep(location="fridge_1"),
                FindObjectStep(item_name="tomato"),
            ),
            PlanResponse(
                result=PlanResult.NOT_POSSIBLE,
                step=2,
                reasons=(
                    PlanReason(code=FailureKind.CONTAINER_CLOSED, about="fridge_1"),
                ),
            ),
        ),
        (
            (
                NavigateToLocationStep(location="fridge_1"),
                OpenStep(location="fridge_1"),
                FindObjectStep(item_name="tomato"),
                PickUpStep(item_name="tomato"),
                NavigateToPersonStep(person=GuestName.JANE),
                GiveStep(item_name="tomato", person=GuestName.JANE),
            ),
            PlanResponse(
                result=PlanResult.UNKNOWN,
                step=3,
                reasons=(
                    PlanReason(code=FailureKind.NOT_SEEN_YET, about="fridge_1"),
                    PlanReason(code=FailureKind.NOT_SEEN_YET, about=GuestName.JANE),
                ),
            ),
        ),
        (
            (
                NavigateToLocationStep(location="bedroom_1"),
                SayStep(text="Hello"),
            ),
            PlanResponse(
                result=PlanResult.NOT_POSSIBLE,
                step=2,
                reasons=(PlanReason(code=FailureKind.NO_LISTENER, about="bedroom_1"),),
            ),
        ),
        (
            (
                NavigateToLocationStep(location="bedroom_1"),
                FindPersonStep(person="waving person"),
                SayStep(text="Hello"),
                NavigateToPersonStep(person=PersonName.OPERATOR),
                AskStep(person=PersonName.OPERATOR, text="Where is the cup?"),
            ),
            PlanResponse(
                result=PlanResult.UNKNOWN,
                step=2,
                reasons=(PlanReason(code=FailureKind.NOT_SEEN_YET, about="bedroom_1"),),
            ),
        ),
    ],
)
def test_check_tells_what_cannot_run_and_what_is_not_known(
    command_world: WorldGraph,
    steps: tuple[PlanStep, ...],
    expected_response: PlanResponse,
) -> None:
    """
    A step that cannot run by the map is refused.

    An object or a person the map lacks may be there, so the plan stays open, but its
    later steps are checked as well.
    """
    checker = PlanChecker(
        world_graph=command_world,
        state=SymbolicState.from_world_graph(
            world_graph=command_world,
            robot_location="living_room_1",
            operator_location="kitchen_1",
        ),
        allowed_identifiers=frozenset(
            {
                PersonName.OPERATOR,
                *command_world.rooms_by_identifier,
                *command_world.places_by_identifier,
            }
        ),
    )

    assert (
        checker.check_plan(plan=InstructionPlan(commands=(CommandPlan(steps=steps),)))
        == expected_response
    )


def test_check_refuses_no_plan_of_the_oracle(
    catalog: CommandCatalog, command_world: WorldGraph
) -> None:
    """
    The plans of the oracle are the best for what the robot knows, whether they find
    what they look for or not, so the check lets each of them run.
    """
    episodes = EpisodeGenerator(
        catalog=catalog, seed=1, episodes_per_world=40, maximum_draws_per_world=120
    ).generate_split(
        split=DatasetSplit.TRAIN, world_graphs=[command_world], episode_count=40
    )
    results = {
        PlanChecker(
            world_graph=command_world,
            state=state,
            allowed_identifiers=instruction.allowed_identifiers,
        )
        .check_plan(plan=plan)
        .result
        for instruction in (episode.drawn_instruction for episode in episodes)
        for state, plan in [
            (instruction.state, instruction.plan),
            *((later.state, later.plan) for later in instruction.follow_ups),
        ]
    }

    assert results == {PlanResult.POSSIBLE, PlanResult.UNKNOWN}
