"""
Turning a spoken instruction on a map into a plan with a trained language model, held by
a grammar to the plan language and to the identifiers of the map.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from functools import cached_property
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from llama_cpp import Llama, LlamaGrammar
from typing_extensions import Any

from cramspeech.plan_dataset.formatting import ChatRole, SingleTurnMapPromptFormatter
from cramspeech.plan_dataset.plan_language import (
    InstructionPlan,
    PlanKeyword,
    PlanStep,
    SayToken,
)
from cramspeech.plan_dataset.state import EpisodeContext


# %% Completions
class CompletionKey(StrEnum):
    """
    The keys of a completion as llama.cpp returns it.
    """

    CHOICES = "choices"
    """
    The generated alternatives, of which the plan model asks for one.
    """

    TEXT = "text"
    """
    What the model wrote, without the prompt.
    """


@dataclass(kw_only=True)
class ModelAnswer:
    """
    What the language model wrote for one instruction.
    """

    text: str
    """
    The plan text the model wrote.
    """

    @classmethod
    def from_json(cls, *, payload: dict[str, Any]) -> ModelAnswer:
        """
        :param payload: The model's completion with one choice, as llama.cpp returns it.
        :return: The answer the completion holds.
        """
        [choice] = payload[CompletionKey.CHOICES]
        return cls(text=choice[CompletionKey.TEXT])


# %% Grammar
class GrammarRuleName(StrEnum):
    """
    The rules of the plan grammar that every map shares.
    """

    ROOT = "root"
    """
    The rule llama.cpp starts from: the commands of an instruction, a blank line apart.
    """

    COMMAND = "command"
    """
    The steps of one command, one per line.
    """

    STEP = "step"
    """
    One call of the plan language.
    """

    LOCATION_IDENTIFIER = "location-identifier"
    """
    An identifier of the map the robot can navigate to.
    """

    SUPERLATIVE = "superlative"
    """
    A comparison attribute that selects one matching object.
    """

    FEATURE = "feature"
    """
    A person attribute to find out.
    """

    TEXT = "text"
    """
    What the robot says: a speech token or words.
    """

    SAY_TOKEN = "say-token"
    """
    A speech token the runtime resolves.
    """

    WORDS = "words"
    """
    Quoted words that need no escaping.
    """


@dataclass(frozen=True, kw_only=True)
class PlanGrammar:
    """
    The plan language on one map as a llama.cpp grammar: every call the plan language
    parses, written as the plan text writes it, with a map identifier as each location.
    """

    location_identifiers: frozenset[str]
    """
    The identifiers of the map the robot can navigate to.
    """

    @classproperty
    def value_rule_names(cls) -> dict[PlanKeyword, GrammarRuleName]:
        """
        The rule that writes the value of each keyword.
        """
        return {
            PlanKeyword.LOCATION: GrammarRuleName.LOCATION_IDENTIFIER,
            PlanKeyword.DESTINATION: GrammarRuleName.LOCATION_IDENTIFIER,
            PlanKeyword.SUPERLATIVE: GrammarRuleName.SUPERLATIVE,
            PlanKeyword.FEATURE: GrammarRuleName.FEATURE,
            PlanKeyword.TEXT: GrammarRuleName.TEXT,
            PlanKeyword.OBJECT: GrammarRuleName.WORDS,
            PlanKeyword.PERSON: GrammarRuleName.WORDS,
        }

    @classproperty
    def word_character_class(cls) -> str:
        """
        The characters of quoted words: anything but a quote, a backslash and the
        characters that break or end a line, so that words parse as a Python string on
        one line without escaping.
        """
        return r'[^"\\\x00-\x1F\x7F-\x9F\u2028\u2029]'

    @staticmethod
    def render_literal(*, text: str) -> str:
        """
        :param text: Text the grammar writes as it is.
        :return: The text as a GBNF string literal.
        """
        return json.dumps(text, ensure_ascii=False)

    def render_value_alternatives(self, *, values: list[str]) -> str:
        """
        :param values: Values of keyword arguments.
        :return: A GBNF rule body that writes any one of the values as the plan text
            quotes it.
        """
        return " | ".join(
            self.render_literal(text=json.dumps(value, ensure_ascii=False))
            for value in values
        )

    def render_call_rule(self, *, step_class: type[PlanStep]) -> str:
        """
        :param step_class: A step of the plan language.
        :return: A GBNF rule body that writes a call of the step, its keyword arguments
            in field order, each optional one only where it is given.
        """
        required_keywords = step_class.required_keywords()
        arguments = []
        for index, keyword in enumerate(step_class.keyword_fields()):
            prefix = ", " if index else f"{step_class.action_name}("
            argument = (
                f"{self.render_literal(text=f'{prefix}{keyword}=')} "
                f"{self.value_rule_names[keyword]}"
            )
            arguments.append(
                argument if keyword in required_keywords else f"({argument})?"
            )
        return " ".join((*arguments, self.render_literal(text=")")))

    def to_gbnf_text(self) -> str:
        """
        :return: The grammar in the GBNF format of llama.cpp, starting at
            :attr:`GrammarRuleName.ROOT`.
        """
        call_rules = {
            f"{action}-{first_keyword}".replace("_", "-"): self.render_call_rule(
                step_class=step_class
            )
            for (action, first_keyword), step_class in PlanStep.parse_table.items()
        }
        quote = self.render_literal(text='"')
        blank_line = self.render_literal(text="\n\n")
        line_break = self.render_literal(text="\n")
        rules = {
            GrammarRuleName.ROOT: f"{GrammarRuleName.COMMAND} "
            f"({blank_line} {GrammarRuleName.COMMAND})*",
            GrammarRuleName.COMMAND: f"{GrammarRuleName.STEP} "
            f"({line_break} {GrammarRuleName.STEP})*",
            GrammarRuleName.STEP: " | ".join(call_rules),
            **call_rules,
            GrammarRuleName.LOCATION_IDENTIFIER: self.render_value_alternatives(
                values=sorted(self.location_identifiers)
            ),
            **{
                self.value_rule_names[keyword]: self.render_value_alternatives(
                    values=list(enum_type)
                )
                for keyword, enum_type in PlanStep.closed_keyword_enums.items()
            },
            GrammarRuleName.TEXT: f"{GrammarRuleName.SAY_TOKEN} | {GrammarRuleName.WORDS}",
            GrammarRuleName.SAY_TOKEN: self.render_value_alternatives(
                values=list(SayToken)
            ),
            GrammarRuleName.WORDS: f"{quote} {self.word_character_class}+ {quote}",
        }
        return "".join(f"{name} ::= {body}\n" for name, body in rules.items())


# %% Plan model
class ComputeDevice(IntEnum):
    """
    Where the language model runs, as the number of its layers llama.cpp moves to the
    graphics card.
    """

    GPU = -1
    """
    Every layer on the graphics card, or on the CPU where llama.cpp was built without
    graphics card support.
    """

    CPU = 0
    """
    Every layer on the CPU.
    """


@dataclass(kw_only=True)
class PlanModel:
    """
    Turns a spoken instruction on a map into a plan with a trained language model in GGUF
    format.
    """

    model_path: Path
    """
    The GGUF file of the trained model.
    """

    device: ComputeDevice = ComputeDevice.GPU
    """
    Where the model runs.
    """

    context_token_count: int = 2048
    """
    The most tokens the prompt and the output may hold together.
    """

    maximum_output_token_count: int = 1024
    """
    The most tokens the model writes for one instruction.
    """

    formatter: SingleTurnMapPromptFormatter = field(
        default_factory=SingleTurnMapPromptFormatter
    )
    """
    Writes the map and the instruction into the prompt the model was trained on.
    """

    @classproperty
    def greedy_temperature(cls) -> float:
        """
        :return: The sampling temperature that always takes the likeliest token, so an
            instruction always gives the same plan.
        """
        return 0.0

    @classproperty
    def no_repetition_penalty(cls) -> float:
        """
        :return: The repetition penalty that leaves the token scores unchanged, since a
            plan repeats the words of the instruction on purpose.
        """
        return 1.0

    @cached_property
    def language_model(self) -> Llama:
        """
        :return: The loaded model.
        """
        return Llama(
            model_path=str(self.model_path),
            n_gpu_layers=self.device,
            n_ctx=self.context_token_count,
            verbose=False,
        )

    def write_plan(
        self, *, instruction: str, context: EpisodeContext
    ) -> InstructionPlan:
        """
        :param instruction: The spoken instruction.
        :param context: The map and where the robot and the operator are.
        :return: The plan of the instruction, whose locations are identifiers of the map.
        :raises SyntaxError: If the output reached :attr:`maximum_output_token_count`
            inside a call, so the plan is cut off.
        :raises MalformedPlanStatement: If the output reached
            :attr:`maximum_output_token_count` between two calls.
        """
        prompt = self.formatter.format_prompt(context=context, instruction=instruction)
        grammar = PlanGrammar(location_identifiers=context.scene.location_identifiers)
        completion = self.language_model.create_completion(
            prompt=prompt.to_chatml_text() + ChatRole.ASSISTANT.chatml_message_opening,
            max_tokens=self.maximum_output_token_count,
            temperature=self.greedy_temperature,
            repeat_penalty=self.no_repetition_penalty,
            grammar=LlamaGrammar.from_string(grammar.to_gbnf_text(), verbose=False),
        )
        answer = ModelAnswer.from_json(payload=completion)
        return InstructionPlan.from_python_text(text=answer.text)
