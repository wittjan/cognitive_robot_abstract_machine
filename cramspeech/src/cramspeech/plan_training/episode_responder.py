"""
Answers the plans a planner writes for an episode, as the plan check and the robot
would.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cramspeech.plan_dataset.dataset import TaskBundle
from cramspeech.plan_dataset.plan_check import PlanChecker
from cramspeech.plan_dataset.planner import PlanExecution
from cramspeech.planning_core.conversation import PlanningConversation
from cramspeech.planning_core.plan_response import PlanResponse, PlanResult
from cramspeech.planning_core.world import WorldSnapshot


@dataclass(kw_only=True)
class EpisodeResponder:
    """
    Checks each plan of one episode on the map and runs it on the truth of the world.
    """

    episode: TaskBundle
    """
    The episode the planner was given.
    """

    maximum_repair_count: int = 3
    """
    How often in a row the check may refuse a plan before the conversation ends.
    """

    maximum_run_count: int = 5
    """
    How many plans run before the conversation ends: a search at three places, a
    question and the plan that follows its answer.
    """

    repair_count: int = 0
    """
    How many plans the check refused since the last one that ran.
    """

    run_count: int = 0
    """
    How many plans ran.
    """

    execution: PlanExecution = field(init=False)
    """
    Runs the plans and keeps the present moment.
    """

    def __post_init__(self) -> None:
        self.execution = self.episode.drawn_instruction.start_execution(
            world_graph=self.episode.world_graph
        )

    @property
    def snapshot(self) -> WorldSnapshot:
        """
        The present moment as the planner may know it.
        """
        return self.execution.state.to_believed_snapshot(
            world_graph=self.episode.world_graph
        )

    def answer_plan(self, *, conversation: PlanningConversation) -> PlanResponse | None:
        """
        :param conversation: The conversation up to the plan to answer.
        :return: Why the check refuses the plan, how it failed or what the operator
            answered, or none if the conversation ends with the plan.
        """
        plan = conversation.plan_turn.plan
        shown_identifiers = self.episode.shown_identifiers(queries=conversation.queries)
        check = PlanChecker(
            world_graph=self.episode.world_graph,
            state=self.execution.state,
            allowed_identifiers=shown_identifiers,
        ).check_plan(plan=plan)
        if check.result is PlanResult.NOT_POSSIBLE:
            self.repair_count += 1
            return check if self.repair_count <= self.maximum_repair_count else None
        self.repair_count = 0
        self.run_count += 1
        response = self.execution.run_plan(
            plan=plan, allowed_identifiers=shown_identifiers
        )
        if (
            response.result is PlanResult.DONE
            or self.run_count == self.maximum_run_count
        ):
            return None
        return response
