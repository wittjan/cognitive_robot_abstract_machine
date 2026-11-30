"""
The plan language of the dataset: one Python call per line, with double-quoted keyword
arguments, and a blank line between the commands of one instruction.
"""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from dataclasses import MISSING, asdict, dataclass, fields
from enum import StrEnum
import json

from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from krrood.utils import recursive_subclasses
from typing_extensions import Self

from cramspeech.plan_dataset.exceptions import MalformedPlanStatement, UnknownPlanStep


# %% vocabulary
class PlanAction(StrEnum):
    """
    The names of the actions a plan calls.
    """

    NAVIGATE = "navigate"
    """
    Drive to a location or to a person.
    """

    PICK_UP = "pick_up"
    """
    Take an object into the hand.
    """

    GIVE = "give"
    """
    Hand the held object to a person.
    """


class PlanKeyword(StrEnum):
    """
    The keyword arguments of a plan call.

    A member is named after the field of the step that holds the argument, in capitals,
    and carries the keyword as written in the plan.
    """

    LOCATION_NAME = "location"
    """
    The room or place a step acts on.
    """

    PERSON_NAME = "person"
    """
    The person a step acts on.
    """

    OBJECT_NAME = "object"
    """
    The object a step acts on.
    """


class PersonName(StrEnum):
    """
    The names of people every map knows.
    """

    OPERATOR = "operator"
    """
    The person who gave the instruction.
    """


# %% steps
@dataclass(frozen=True, kw_only=True)
class PlanStep(ABC):
    """
    One call of the plan language.

    A subclass names its action and declares one string field per keyword argument, in
    the order the call writes them.
    """

    @classproperty
    @abstractmethod
    def action_name(cls) -> PlanAction:
        """
        The action this step calls.
        """

    @classproperty
    @memoize
    def parse_table(cls) -> dict[tuple[PlanAction, PlanKeyword], type[PlanStep]]:
        """
        Every step class by the action it calls and its first keyword, which together
        tell the steps of one action apart.
        """
        return {
            (
                step_class.action_name,
                PlanKeyword[fields(step_class)[0].name.upper()],
            ): step_class
            for step_class in recursive_subclasses(PlanStep)
        }

    @classmethod
    def from_keyword_arguments(
        cls, *, keyword_arguments: dict[PlanKeyword, str]
    ) -> Self:
        """
        :param keyword_arguments: The value of each keyword of the call.
        :return: The step with these arguments.
        """
        return cls(
            **{
                keyword.name.lower(): value
                for keyword, value in keyword_arguments.items()
            }
        )

    def keyword_arguments(self) -> dict[PlanKeyword, str]:
        """
        :return: The value of each keyword of the call, in the order the call writes
            them.
        """
        return {
            PlanKeyword[name.upper()]: value for name, value in asdict(self).items()
        }

    def render_call(self) -> str:
        """
        :return: The call as one line of plan text.
        """
        arguments = ", ".join(
            f"{keyword.value}={json.dumps(value, ensure_ascii=False)}"
            for keyword, value in self.keyword_arguments().items()
            if value is not None
        )
        return f"{self.action_name.value}({arguments})"

    @classmethod
    def parse_call(cls, *, line: str) -> PlanStep:
        """
        :param line: One line of plan text.
        :return: The step it calls.
        :raises MalformedPlanStatement: If the line is not a call with valid string
            keyword arguments.
        :raises UnknownPlanStep: If no step is called this way.
        """
        call = ast.parse(line, mode="eval").body
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and not call.args
            and call.keywords
        ):
            raise MalformedPlanStatement(statement_text=line)
        if not all(
            argument.arg is not None
            and isinstance(argument.value, ast.Constant)
            and isinstance(argument.value.value, str)
            for argument in call.keywords
        ):
            raise MalformedPlanStatement(statement_text=line)
        if call.func.id not in PlanAction:
            first_keyword = call.keywords[0].arg or ""
            raise UnknownPlanStep(action_name=call.func.id, first_keyword=first_keyword)
        if not all(argument.arg in PlanKeyword for argument in call.keywords):
            raise MalformedPlanStatement(statement_text=line)
        keyword_arguments = {
            PlanKeyword(argument.arg): str(argument.value.value)
            for argument in call.keywords
            if argument.arg is not None and isinstance(argument.value, ast.Constant)
        }
        if len(keyword_arguments) != len(call.keywords):
            raise MalformedPlanStatement(statement_text=line)
        key = (PlanAction(call.func.id), next(iter(keyword_arguments)))
        if key not in PlanStep.parse_table:
            raise UnknownPlanStep(action_name=call.func.id, first_keyword=key[1].value)
        step_class = PlanStep.parse_table[key]
        step_fields = fields(step_class)
        allowed_keywords = {
            PlanKeyword[step_field.name.upper()] for step_field in step_fields
        }
        required_keywords = {
            PlanKeyword[step_field.name.upper()]
            for step_field in step_fields
            if step_field.default is MISSING and step_field.default_factory is MISSING
        }
        provided_keywords = set(keyword_arguments)
        if not (required_keywords <= provided_keywords <= allowed_keywords):
            raise MalformedPlanStatement(statement_text=line)
        return step_class.from_keyword_arguments(keyword_arguments=keyword_arguments)


@dataclass(frozen=True, kw_only=True)
class NavigateToLocationStep(PlanStep):
    """
    Drive to a room or a place.
    """

    location_name: str
    """
    The identifier of the room or place.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.NAVIGATE


@dataclass(frozen=True, kw_only=True)
class NavigateToPersonStep(PlanStep):
    """
    Drive to where a person is.
    """

    person_name: str
    """
    The name of the person.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.NAVIGATE


@dataclass(frozen=True, kw_only=True)
class PickUpStep(PlanStep):
    """
    Take an object from the place the robot stands at.
    """

    object_name: str
    """
    The identifier of the object.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.PICK_UP


@dataclass(frozen=True, kw_only=True)
class GiveStep(PlanStep):
    """
    Hand the held object to a person the robot stands next to.
    """

    object_name: str
    """
    The identifier of the held object.
    """

    person_name: str
    """
    The name of the person who receives it.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.GIVE


# %% plans
@dataclass(frozen=True, kw_only=True)
class CommandPlan:
    """
    The steps that carry out one command of an instruction.
    """

    steps: tuple[PlanStep, ...]
    """
    The steps in the order the robot carries them out.
    """

    def to_python_text(self) -> str:
        """
        :return: The steps, one call per line.
        """
        return "\n".join(step.render_call() for step in self.steps)

    @classmethod
    def from_python_text(cls, *, text: str) -> CommandPlan:
        """
        :param text: One call per line.
        :return: The plan the text writes.
        :raises MalformedPlanStatement: If the text has no calls.
        """
        lines = text.splitlines()
        if not lines or any(not line.strip() for line in lines):
            raise MalformedPlanStatement(statement_text=text)
        return cls(steps=tuple(PlanStep.parse_call(line=line) for line in lines))


@dataclass(frozen=True, kw_only=True)
class InstructionPlan:
    """
    The plan for a whole spoken instruction, one command plan per command.
    """

    commands: tuple[CommandPlan, ...]
    """
    The plans of the commands in the order they are spoken.
    """

    @property
    def steps(self) -> tuple[PlanStep, ...]:
        """
        Every step of every command, in order.
        """
        return tuple(step for command in self.commands for step in command.steps)

    def to_python_text(self) -> str:
        """
        :return: The command plans, separated by a blank line.
        """
        return "\n\n".join(command.to_python_text() for command in self.commands)

    @classmethod
    def from_python_text(cls, *, text: str) -> InstructionPlan:
        """
        :param text: Command plans separated by a blank line.
        :return: The plan the text writes.
        :raises MalformedPlanStatement: If the text or a command block is empty.
        :raises SyntaxError: If a line is not Python.
        """
        if not text.strip():
            raise MalformedPlanStatement(statement_text=text)
        return cls(
            commands=tuple(
                CommandPlan.from_python_text(text=command_text)
                for command_text in text.split("\n\n")
            )
        )
