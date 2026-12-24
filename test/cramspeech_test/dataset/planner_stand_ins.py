"""
Stand-ins for a plan model, so the evaluation runs without a language model.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, replace

from cramspeech.planning_core.conversation import (
    InstructionPlanner,
    PlanExchange,
    PlanningConversation,
    QuestionAnswerer,
)
from cramspeech.planning_core.exceptions import (
    MalformedPlanStatement,
    PlanLanguageError,
)
from cramspeech.planning_core.plan_response import PlanResponse
from cramspeech.planning_core.world import (
    WorldSnapshot,
)


# %% Planners
@dataclass(kw_only=True)
class PlannerRepeatingConversations(InstructionPlanner):
    """
    Gives the stored conversation of each instruction, whatever the world.
    """

    conversations_by_instruction: dict[str, PlanningConversation]
    """
    The conversation to give, by the instruction it plans.
    """

    def plan_instruction(
        self,
        *,
        instruction: str,
        snapshot: WorldSnapshot,
    ) -> PlanningConversation | PlanLanguageError:
        return self.repeat_until_plan(instruction=instruction, answered_turn_count=0)

    def continue_conversation(
        self,
        *,
        conversation: PlanningConversation,
        response: PlanResponse,
        snapshot: WorldSnapshot,
    ) -> PlanningConversation | PlanLanguageError:
        return self.repeat_until_plan(
            instruction=conversation.instruction,
            answered_turn_count=len(conversation.exchanges) + 1,
        )

    def repeat_until_plan(
        self, *, instruction: str, answered_turn_count: int
    ) -> PlanningConversation:
        """
        :param instruction: The instruction of a stored conversation.
        :param answered_turn_count: How many turns were given and answered so far.
        :return: The conversation up to the next plan after them.
        """
        conversation = self.conversations_by_instruction[instruction]
        for index, exchange in enumerate(conversation.exchanges):
            if index >= answered_turn_count and isinstance(exchange, PlanExchange):
                return replace(
                    conversation,
                    exchanges=conversation.exchanges[:index],
                    plan_turn=exchange.turn,
                )
        return conversation


@dataclass(kw_only=True)
class PlannerWritingNothing(InstructionPlanner):
    """
    Writes an empty turn for every instruction, which is no tool call and no plan.
    """

    def plan_instruction(
        self,
        *,
        instruction: str,
        snapshot: WorldSnapshot,
    ) -> PlanningConversation | PlanLanguageError:
        return MalformedPlanStatement(statement_text="")

    def continue_conversation(
        self,
        *,
        conversation: PlanningConversation,
        response: PlanResponse,
        snapshot: WorldSnapshot,
    ) -> PlanningConversation | PlanLanguageError:
        return MalformedPlanStatement(statement_text="")


# %% Question answerers
@dataclass(kw_only=True)
class AnswererRepeatingAnswers(QuestionAnswerer):
    """
    Gives the stored answer of each question.
    """

    answers_by_question: dict[str, str]
    """
    The answer to give, by question.
    """

    def answer_question(self, *, question: str) -> str:
        return self.answers_by_question[question]
