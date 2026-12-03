"""
Generates episodes: a spoken instruction of one to three commands for a map, with the
plan that carries it out, verified before anything is written.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from random import Random
import string

from cramspeech.plan_dataset.exceptions import UnverifiedOraclePlan
from cramspeech.plan_dataset.plan_language import CommandPlan, InstructionPlan
from cramspeech.plan_dataset.state import EpisodeContext
from cramspeech.plan_dataset.templates import (
    ChoiceBalance,
    CommandKind,
    CommandPart,
    CommandTemplate,
    CommandTemplateRegistry,
    CommandWriter,
    Focus,
    NoFocus,
    UtteranceStyle,
    WrittenCommand,
)
from cramspeech.plan_dataset.verifier import PlanVerifier, VerificationResult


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

    command_kinds: tuple[CommandKind, ...]
    """
    The templates that wrote the instruction, in spoken order.
    """

    utterance_style: UtteranceStyle
    """
    How the instruction is worded.
    """

    instruction: str
    """
    What the operator says.
    """

    plan: InstructionPlan
    """
    What the robot does.
    """

    named_entity_identifiers: tuple[frozenset[str], ...]
    """
    The identifiers of the rooms, places, objects and people each command names, in the
    order of the plan's commands.
    """


@dataclass(kw_only=True)
class EpisodeGenerator:
    """
    Writes verified episodes.
    """

    maximum_command_count: int = 3
    """
    The most commands the plan of one instruction holds.

    A spoken command that refers back to its first task, such as *then do the same with
    a bowl*, holds two.
    """

    attempts_per_main_template: int = 3
    """
    How many commands a main template writes before the next one is tried, since each
    names other entities.
    """

    reversed_order_probability: float = 0.5
    """
    How likely two commands are spoken with the one the robot does first last.
    """

    def generate_episode(
        self,
        *,
        context: EpisodeContext,
        random_number_generator: Random,
        kind_balance: ChoiceBalance[CommandKind],
    ) -> GeneratedEpisode | None:
        """
        :param context: The map of the episode and its states.
        :param random_number_generator: Chooses the commands, what they name and how
            they are worded.
        :param kind_balance: The command kinds the dataset holds so far, of which the
            rarest the map allows are written. It is left unchanged.
        :return: An episode whose commands name disjoint entities and whose plan
            verifies on the truth, or none if the map allows no command or the chained
            commands interfere.
        """
        episode_balance = ChoiceBalance(
            counts=Counter(kind_balance.counts), weights=kind_balance.weights
        )
        writer = CommandWriter(
            context=context,
            random_number_generator=random_number_generator,
            kind_balance=episode_balance,
        )
        commands: list[WrittenCommand] = []
        used_identifiers: frozenset[str] = frozenset()
        plan_command_count = random_number_generator.randint(
            1, self.maximum_command_count
        )
        while (
            remaining_plan_count := plan_command_count
            - sum(len(command.plans) for command in commands)
        ) > 0:
            command = self.write_rarest_command(
                writer=writer,
                used_identifiers=used_identifiers,
                required_identifier=(
                    None if commands else context.changed_entity_identifier
                ),
                maximum_plan_count=(
                    remaining_plan_count if commands else self.maximum_command_count
                ),
            )
            if command is None:
                break
            commands.append(command)
            episode_balance.counts.update(command.kinds)
            used_identifiers |= command.referenced_entity_identifiers
        if not commands:
            return None
        utterance_style = random_number_generator.choice(list(UtteranceStyle))
        instruction = self.word_instruction(
            utterances=[command.instruction for command in commands],
            utterance_style=utterance_style,
            random_number_generator=random_number_generator,
        )
        plan = InstructionPlan(
            commands=tuple(plan for command in commands for plan in command.plans)
        )
        named_entity_identifiers = tuple(
            command.referenced_entity_identifiers
            for command in commands
            for _ in command.plans
        )
        if not self.verify(
            context=context,
            instruction=instruction,
            plan=plan,
            named_entity_identifiers=named_entity_identifiers,
        ).is_verified:
            return None
        return GeneratedEpisode(
            context=context,
            command_kinds=tuple(kind for command in commands for kind in command.kinds),
            utterance_style=utterance_style,
            instruction=instruction,
            plan=plan,
            named_entity_identifiers=named_entity_identifiers,
        )

    def write_rarest_command(
        self,
        *,
        writer: CommandWriter,
        used_identifiers: frozenset[str],
        required_identifier: str | None,
        maximum_plan_count: int,
    ) -> WrittenCommand | None:
        """
        :param writer: Chooses what the command names, the rarest kinds first.
        :param used_identifiers: The entities earlier commands of the instruction name.
        :param required_identifier: An entity the command must name, or none.
        :param maximum_plan_count: The most plan commands the command may write.
        :return: A command of the rarest main template that names the required entity
            and none of the used ones, or none if no template writes such a command.
        """
        for template in CommandTemplateRegistry.templates_needing(
            focus_type=NoFocus, writer=writer
        ):
            for _ in range(self.attempts_per_main_template):
                command = self.write_parts(writer=writer, main_template=template)
                if (
                    command is not None
                    and len(command.plans) <= maximum_plan_count
                    and not command.referenced_entity_identifiers & used_identifiers
                    and (
                        required_identifier is None
                        or required_identifier in command.referenced_entity_identifiers
                    )
                ):
                    return command
        return None

    def write_parts(
        self, *, writer: CommandWriter, main_template: CommandTemplate
    ) -> WrittenCommand | None:
        """
        :param writer: Chooses what the command names, the rarest kinds first.
        :param main_template: The template that starts the command.
        :return: The command of the main template, each part followed by the rarest
            follow-up the map allows, or none if the main template or no follow-up can
            be written.
        """
        candidates = [main_template]
        focus: Focus = NoFocus()
        parts = []
        while candidates:
            written = next(
                (
                    (template, part)
                    for template in candidates
                    if (part := template.write_part(writer=writer, focus=focus))
                    is not None
                ),
                None,
            )
            if written is None:
                return None
            template, part = written
            parts.append(part)
            focus = part.focus
            candidates = (
                []
                if template.left_focus_type is NoFocus
                else CommandTemplateRegistry.templates_needing(
                    focus_type=template.left_focus_type, writer=writer
                )
            )
        return self.assemble_command(writer=writer, parts=parts)

    def write_command(
        self, *, writer: CommandWriter, kinds: tuple[CommandKind, ...]
    ) -> WrittenCommand | None:
        """
        :param writer: Chooses what the command names.
        :param kinds: A main template and its follow-ups, each acting on the focus the
            one before leaves.
        :return: The command, or none if the map offers nothing a template can name.
        :raises UnverifiedOraclePlan: If the plan the templates wrote does not verify.
        """
        focus: Focus = NoFocus()
        parts = []
        for kind in kinds:
            part = CommandTemplateRegistry.templates[kind].write_part(
                writer=writer, focus=focus
            )
            if part is None:
                return None
            parts.append(part)
            focus = part.focus
        return self.assemble_command(writer=writer, parts=parts)

    def assemble_command(
        self, *, writer: CommandWriter, parts: list[CommandPart]
    ) -> WrittenCommand:
        """
        :param writer: Knows the map of the episode.
        :param parts: A main part and its follow-ups.
        :return: The command the parts say together.
        :raises UnverifiedOraclePlan: If the plan the parts wrote does not verify.
        """
        instruction = " ".join(part.utterance for part in parts)
        plans = (
            CommandPlan(steps=tuple(step for part in parts for step in part.steps)),
            *(
                CommandPlan(steps=part.next_command_steps)
                for part in parts
                if part.next_command_steps
            ),
        )
        referenced_entity_identifiers = frozenset(
            identifier
            for part in parts
            for identifier in part.referenced_entity_identifiers
        )
        plan = InstructionPlan(commands=plans)
        result = self.verify(
            context=writer.context,
            instruction=instruction,
            plan=plan,
            named_entity_identifiers=(referenced_entity_identifiers,) * len(plans),
        )
        if not result.is_verified:
            raise UnverifiedOraclePlan(plan_text=plan.to_python_text(), result=result)
        return WrittenCommand(
            instruction=instruction,
            plans=plans,
            referenced_entity_identifiers=referenced_entity_identifiers,
            kinds=tuple(part.kind for part in parts),
        )

    @staticmethod
    def verify(
        *,
        context: EpisodeContext,
        instruction: str,
        plan: InstructionPlan,
        named_entity_identifiers: tuple[frozenset[str], ...],
    ) -> VerificationResult:
        """
        :param context: The map of the episode and its states.
        :param instruction: What the operator says.
        :param plan: The plan for the instruction.
        :param named_entity_identifiers: What each command of the instruction names.
        :return: How the plan fares on the truth, with what the map shows and the names
            the instruction says counted as revealed.
        """
        return PlanVerifier().verify_plan(
            plan_text=plan.to_python_text(),
            scene=context.scene,
            truth_state=context.truth_state,
            map_state=context.map_state,
            named_entity_identifiers=named_entity_identifiers,
            revealed_entity_identifiers=context.revealed_entity_identifiers
            | context.spoken_person_names(instruction=instruction),
        )

    def word_instruction(
        self,
        *,
        utterances: list[str],
        utterance_style: UtteranceStyle,
        random_number_generator: Random,
    ) -> str:
        """
        :param utterances: The spoken commands in the order the robot carries them out.
        :param utterance_style: How to word the instruction.
        :param random_number_generator: Chooses the connectors.
        :return: The commands joined into one instruction. Two commands may be spoken
            in reverse order, with *but first* before the one the robot does first.
        """
        if (
            len(utterances) == 2
            and random_number_generator.random() < self.reversed_order_probability
        ):
            sentence = f"{utterances[1]}, but first {utterances[0]}"
        elif len(utterances) == 3:
            sentence = (
                f"{utterances[0]}, then {utterances[1]}, and finally {utterances[2]}"
            )
        else:
            sentence = ", then ".join(utterances)
        if utterance_style is UtteranceStyle.TRANSCRIBED_LOWERCASE:
            return sentence.casefold().translate(
                str.maketrans("", "", string.punctuation)
            )
        return sentence[0].upper() + sentence[1:]
