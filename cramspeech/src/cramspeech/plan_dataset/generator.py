"""
Generates episodes: a spoken command for a map, with the plan that carries it out,
verified before anything is written.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from cramspeech.plan_dataset.exceptions import (
    NoFeasibleCommandTemplate,
    UnverifiedOraclePlan,
)
from cramspeech.plan_dataset.plan_language import InstructionPlan
from cramspeech.plan_dataset.state import EpisodeContext
from cramspeech.plan_dataset.templates import (
    CommandKind,
    CommandTemplate,
    CommandTemplateRegistry,
    UtteranceStyle,
)
from cramspeech.plan_dataset.verifier import GoalSpecification, PlanVerifier


# %% episodes
@dataclass(frozen=True, kw_only=True)
class GeneratedEpisode:
    """
    One spoken instruction with the plan that carries it out, before it is formatted.
    """

    context: EpisodeContext
    """
    The map and its states.
    """

    command_kind: CommandKind
    """
    The kind of command the instruction speaks.
    """

    instruction: str
    """
    What the operator says.
    """

    plan: InstructionPlan
    """
    What the robot does.
    """

    goals: tuple[GoalSpecification, ...]
    """
    What the plan must achieve.
    """

    referenced_entity_identifiers: frozenset[str]
    """
    The identifiers of the rooms, places and objects the instruction names.
    """


@dataclass(kw_only=True)
class EpisodeGenerator:
    """
    Writes verified episodes.
    """

    utterance_style: UtteranceStyle = UtteranceStyle.OFFICIAL
    """
    How the instructions are worded.
    """

    @staticmethod
    def feasible_templates(*, context: EpisodeContext) -> tuple[CommandTemplate, ...]:
        """
        :param context: The map of the episode and its states.
        :return: The command templates that can be written in this context.
        """
        return tuple(
            template
            for template in CommandTemplateRegistry.templates
            if template.is_feasible(context=context)
        )

    def generate_episode(
        self, *, context: EpisodeContext, random_number_generator: Random
    ) -> GeneratedEpisode:
        """
        :param context: The map of the episode and its states.
        :param random_number_generator: Chooses the template and what it names.
        :return: An episode with one command, whose plan verifies on the truth with
            every identifier the map shows counted as revealed.
        :raises NoFeasibleCommandTemplate: If no template can be written in the map.
        :raises UnverifiedOraclePlan: If the plan a template wrote does not verify.
        """
        feasible_templates = self.feasible_templates(context=context)
        if not feasible_templates:
            raise NoFeasibleCommandTemplate()
        template = random_number_generator.choice(feasible_templates)
        command = template.write_command(
            context=context,
            utterance_style=self.utterance_style,
            random_number_generator=random_number_generator,
        )
        plan = InstructionPlan(commands=(command.plan,))
        result = PlanVerifier().verify_plan(
            plan_text=plan.to_python_text(),
            scene=context.scene,
            truth_state=context.truth_state,
            goals=command.goals,
            revealed_entity_identifiers=context.revealed_entity_identifiers,
        )
        if not result.is_verified:
            raise UnverifiedOraclePlan(plan_text=plan.to_python_text(), result=result)
        return GeneratedEpisode(
            context=context,
            command_kind=template.kind,
            instruction=command.instruction,
            plan=plan,
            goals=command.goals,
            referenced_entity_identifiers=command.referenced_entity_identifiers,
        )
