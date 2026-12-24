"""
The answers a planner gets to its plans for an episode.
"""

from __future__ import annotations

from dataclasses import replace

from cramspeech.plan_dataset.commands import CommandCatalog
from cramspeech.plan_dataset.dataset import DatasetSplit, EpisodeGenerator
from cramspeech.plan_training.episode_responder import EpisodeResponder
from cramspeech.planning_core.conversation import PlanTurn
from cramspeech.planning_core.plan_language import InstructionPlan
from cramspeech.planning_core.plan_response import PlanResult
from cramspeech.planning_core.world import WorldGraph


def test_conversation_ends_when_the_repairs_are_used_up(
    catalog: CommandCatalog, command_world: WorldGraph
) -> None:
    """
    A plan that gives away what the robot never took is refused as often as a plan may
    be repaired, without moving the robot, and then ends the conversation.
    """
    [episode] = EpisodeGenerator(catalog=catalog, seed=0).generate_split(
        split=DatasetSplit.TRAIN, world_graphs=[command_world], episode_count=1
    )
    responder = EpisodeResponder(episode=episode)
    conversation = replace(
        episode.conversation,
        plan_turn=PlanTurn(
            plan=InstructionPlan.from_python_text(
                text='give(object="unicorn", person="operator")'
            )
        ),
    )

    responses = [
        responder.answer_plan(conversation=conversation)
        for _ in range(responder.maximum_repair_count)
    ]

    assert {response.result for response in responses} == {PlanResult.NOT_POSSIBLE}
    assert responder.answer_plan(conversation=conversation) is None
    assert responder.execution.state == episode.drawn_instruction.state
