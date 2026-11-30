"""
Stand-ins for the language model of the plan model, so tests run without a trained
model.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field

from cramspeech.inference.plan_model import CompletionKey
from krrood.patterns.called_positionally import called_positionally
from typing_extensions import Any


# %% Language model
@dataclass(kw_only=True)
class LanguageModelWritingText:
    """
    Takes the place of :class:`llama_cpp.Llama`: writes the same text for every prompt.
    """

    text: str
    """
    What the model writes.
    """

    prompts: list[str] = field(default_factory=list)
    """
    The prompt of each :meth:`create_completion` call, in call order.
    """

    completion_settings: list[dict[str, Any]] = field(default_factory=list)
    """
    The other keyword arguments of each :meth:`create_completion` call, in call order.
    """

    def create_completion(self, *, prompt: str, **settings: Any) -> dict[str, Any]:
        """
        :return: :attr:`text` as the one choice of a completion, in the shape llama.cpp
            returns it.
        """
        self.prompts.append(prompt)
        self.completion_settings.append(settings)
        return {CompletionKey.CHOICES: [{CompletionKey.TEXT: self.text}]}


# %% Tokenizer
@dataclass(kw_only=True)
class LanguageModelCountingWords:
    """
    Takes the place of :class:`llama_cpp.Llama` as a tokenizer: every word of the text
    is one token.
    """

    @called_positionally
    def tokenize(
        self, text: bytes, add_bos: bool = True, special: bool = False
    ) -> list[int]:
        """
        :return: One token per whitespace-separated word of the text.
        """
        return list(range(len(text.split())))
