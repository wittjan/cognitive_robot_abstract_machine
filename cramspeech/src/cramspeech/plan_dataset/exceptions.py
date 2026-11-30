"""
Errors of generating the dataset: maps that do not fit the scene, plans that are not in
the plan language, plans the verifier rejects and records over the token budget.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from cramspeech.plan_dataset.verifier import VerificationResult


# %% ProcTHOR houses
@dataclass(kw_only=True)
class UnknownProcthorType(DataclassException):
    """
    Raised when a ProcTHOR house holds an object or room of a type that is neither
    mapped to an annotation nor listed as non-interactive.
    """

    type_name: str
    """
    The ProcTHOR type that has no mapping.
    """

    entity_identifier: str
    """
    The identifier of the object or room of that type.
    """

    def error_message(self) -> str:
        return (
            f"{self.entity_identifier} has the ProcTHOR type {self.type_name}, which "
            f"has no mapping."
        )

    def suggest_correction(self) -> str:
        return (
            f"Map {self.type_name} to an annotation class, or list it as a "
            f"non-interactive type if the robot never acts on it."
        )


# %% scene
@dataclass(kw_only=True)
class UnknownRoomKind(DataclassException):
    """
    Raised when a room of a world is none of the kinds a scene knows.
    """

    room_name: str
    """
    The name the room is annotated with.
    """

    def error_message(self) -> str:
        return f"The room {self.room_name} is of no known room kind."

    def suggest_correction(self) -> str:
        return "Add a member for this kind of room to RoomKind."


@dataclass(kw_only=True)
class UnresolvableRoomMembership(DataclassException):
    """
    Raised when the position of furniture lies inside no floor or inside several floors,
    so no single room holds it.
    """

    entity_name: str
    """
    The name of the body that stands in no single room.
    """

    matching_room_identifiers: tuple[str, ...]
    """
    The identifiers of the rooms whose floor holds the body, none or several.
    """

    def error_message(self) -> str:
        return (
            f"{self.entity_name} stands in {len(self.matching_room_identifiers)} "
            f"rooms: {', '.join(self.matching_room_identifiers)}."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that the floors of the map cover its furniture without overlapping."
        )


# %% plan language
@dataclass(kw_only=True)
class MalformedPlanStatement(DataclassException):
    """
    Raised when a line of plan text is not a call with string keyword arguments.
    """

    statement_text: str
    """
    The line that is not a call of the plan language.
    """

    def error_message(self) -> str:
        return f"The plan line {self.statement_text!r} is not a call with string keyword arguments."

    def suggest_correction(self) -> str:
        return 'Write each line as action(keyword="value").'


@dataclass(kw_only=True)
class UnknownPlanStep(DataclassException):
    """
    Raised when a call names an action and first keyword that no plan step has.
    """

    action_name: str
    """
    The name of the called action.
    """

    first_keyword: str
    """
    The first keyword argument of the call.
    """

    def error_message(self) -> str:
        return (
            f"No plan step is called as {self.action_name}({self.first_keyword}=...)."
        )

    def suggest_correction(self) -> str:
        return "Use one of the actions and keywords of the plan language."


# %% episodes
@dataclass(kw_only=True)
class NoFeasibleCommandTemplate(DataclassException):
    """
    Raised when no command template can be written in an episode context.
    """

    def error_message(self) -> str:
        return "No command template is feasible in this scene."

    def suggest_correction(self) -> str:
        return "Add a template that the scene allows, or use a scene with more places."


@dataclass(kw_only=True)
class UnverifiedOraclePlan(DataclassException):
    """
    Raised when the plan a template wrote does not verify, which is a bug of the
    template and never a property of the data.
    """

    plan_text: str
    """
    The plan that failed.
    """

    result: VerificationResult
    """
    Why the verifier rejected it.
    """

    def error_message(self) -> str:
        return f"The plan\n{self.plan_text}\nfailed verification: {self.result}."

    def suggest_correction(self) -> str:
        return "Fix the template that wrote the plan, or the verifier rule it breaks."


# %% export
@dataclass(kw_only=True)
class TokenBudgetExceeded(DataclassException):
    """
    Raised when a record has more tokens than the model's context holds.
    """

    token_count: int
    """
    The tokens of the record.
    """

    token_budget: int
    """
    The most tokens a record may have.
    """

    def error_message(self) -> str:
        return f"A record has {self.token_count} tokens, over the budget of {self.token_budget}."

    def suggest_correction(self) -> str:
        return "Shorten the map shown in the prompt, or raise the token budget."
