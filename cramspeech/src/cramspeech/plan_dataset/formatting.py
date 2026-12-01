"""
Formats an episode as the chat the language model is trained on: a system prompt, the map
and the spoken instruction as the user's turn, and the plan as the assistant's answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import TYPE_CHECKING

from cramspeech.plan_dataset.plan_language import PersonName

if TYPE_CHECKING:
    from cramspeech.plan_dataset.generator import GeneratedEpisode
    from cramspeech.plan_dataset.scene import SceneRoom, ScenePlace
    from cramspeech.plan_dataset.state import EpisodeContext


# %% resources
class PlanDatasetResourcePath(PathEnumeration):
    """
    The files the dataset package ships and reads.
    """

    SYSTEM_PROMPT = Path(__file__).parent / "resources" / "system_prompt.md"
    """
    What the language model is told before every instruction.
    """


# %% chat messages
class ChatRole(StrEnum):
    """
    Who writes a chat message.
    """

    SYSTEM = "system"
    """
    The instructions to the model.
    """

    USER = "user"
    """
    The map and the spoken instruction.
    """

    ASSISTANT = "assistant"
    """
    The plan.
    """

    @property
    def chatml_message_opening(self) -> str:
        """
        The text that opens a message of this role in the ChatML format, before its
        content.
        """
        return f"{ChatMarkerToken.START}{self}\n"


class ChatMessageKey(StrEnum):
    """
    The keys of a chat message in a training record.
    """

    ROLE = "role"
    """
    Who wrote the message.
    """

    CONTENT = "content"
    """
    What the message says.
    """


class ChatRecordKey(StrEnum):
    """
    The keys of a training record.
    """

    MESSAGES = "messages"
    """
    The chat of the record.
    """


class ChatMarkerToken(StrEnum):
    """
    The special tokens that frame a message in the ChatML format.
    """

    START = "<|im_start|>"
    """
    Opens a message, followed by its role.
    """

    END = "<|im_end|>"
    """
    Closes a message.
    """


@dataclass(frozen=True, kw_only=True)
class ChatMessage:
    """
    One message of a chat.
    """

    role: ChatRole
    """
    Who wrote the message.
    """

    content: str
    """
    What the message says.
    """

    def to_json(self) -> dict[str, str]:
        """
        :return: The message as a training record writes it.
        """
        return {ChatMessageKey.ROLE: self.role, ChatMessageKey.CONTENT: self.content}

    @classmethod
    def from_json(cls, *, payload: dict[str, str]) -> ChatMessage:
        """
        :param payload: The message as :meth:`to_json` writes it.
        :return: The message.
        """
        return cls(
            role=ChatRole(payload[ChatMessageKey.ROLE]),
            content=payload[ChatMessageKey.CONTENT],
        )

    def to_chatml_text(self) -> str:
        """
        :return: The message as the language model reads it, framed in ChatML.
        """
        return (
            f"{self.role.chatml_message_opening}{self.content}{ChatMarkerToken.END}\n"
        )


@dataclass(frozen=True, kw_only=True)
class RenderedText:
    """
    Formatted prompt text together with every entity identifier it prints.
    """

    text: str
    """
    The formatted text.
    """

    revealed_entity_identifiers: frozenset[str]
    """
    The identifiers printed in :attr:`text`.
    """


@dataclass(frozen=True, kw_only=True)
class FormattedEpisode:
    """
    An episode as a chat, with the identifiers the chat shows.
    """

    messages: tuple[ChatMessage, ...]
    """
    The system prompt, the user's turn and, once answered, the assistant's plan.
    """

    revealed_entity_identifiers: frozenset[str]
    """
    The identifiers the user's turn prints.
    """

    def to_json(self) -> dict[str, list[dict[str, str]]]:
        """
        :return: The training record of the chat.
        """
        return {
            ChatRecordKey.MESSAGES: [message.to_json() for message in self.messages]
        }

    def to_record_text(self) -> str:
        """
        :return: The training record as one line of JSON Lines text.
        """
        return json.dumps(self.to_json(), ensure_ascii=False)

    def to_chatml_text(self) -> str:
        """
        :return: The whole chat as the language model reads it.
        """
        return "".join(message.to_chatml_text() for message in self.messages)


# %% formatter
@dataclass(kw_only=True)
class SingleTurnMapPromptFormatter:
    """
    Puts the whole map in the user's turn, so the model answers in one turn.
    """

    @cached_property
    def system_prompt(self) -> str:
        """
        What the language model is told before every instruction.
        """
        return PlanDatasetResourcePath.SYSTEM_PROMPT.read_text().strip()

    def format_prompt(
        self, *, context: EpisodeContext, instruction: str
    ) -> FormattedEpisode:
        """
        :param context: The map and its states.
        :param instruction: What the operator says.
        :return: The chat up to the plan, whose revealed identifiers are exactly the ones
            the user's turn prints.
        """
        rendered_user_turn = self.render_user_turn(
            context=context, instruction=instruction
        )
        return FormattedEpisode(
            messages=(
                ChatMessage(role=ChatRole.SYSTEM, content=self.system_prompt),
                ChatMessage(role=ChatRole.USER, content=rendered_user_turn.text),
            ),
            revealed_entity_identifiers=rendered_user_turn.revealed_entity_identifiers,
        )

    def format_episode(self, *, episode: GeneratedEpisode) -> FormattedEpisode:
        """
        :param episode: A generated episode.
        :return: The chat of :meth:`format_prompt` answered with the episode's plan.
        """
        prompt = self.format_prompt(
            context=episode.context, instruction=episode.instruction
        )
        return replace(
            prompt,
            messages=(
                *prompt.messages,
                ChatMessage(
                    role=ChatRole.ASSISTANT, content=episode.plan.to_python_text()
                ),
            ),
        )

    def render_user_turn(
        self, *, context: EpisodeContext, instruction: str
    ) -> RenderedText:
        """
        :param context: The map and its states.
        :param instruction: What the operator says.
        :return: The user's turn with every entity identifier it prints.
        """
        [operator] = [
            person
            for person in context.map_state.people
            if person.name == PersonName.OPERATOR
        ]
        visible_object_places = frozenset(
            scene_object.place_identifier for scene_object in context.visible_objects
        )
        rendered_rooms = tuple(
            self.render_room_line(
                context=context,
                room=room,
                visible_object_places=visible_object_places,
            )
            for room in context.scene.rooms
        )
        revealed = frozenset(
            (
                context.map_state.robot_location,
                operator.location,
                *context.spoken_person_names(instruction=instruction),
                *(
                    identifier
                    for rendered_room in rendered_rooms
                    for identifier in rendered_room.revealed_entity_identifiers
                ),
            )
        )
        text = "\n".join(
            [
                f"Robot location: {context.map_state.robot_location}",
                f"Operator location: {operator.location}",
                "",
                "Map:",
                *(rendered_room.text for rendered_room in rendered_rooms),
                "",
                f"Instruction: {instruction}",
            ]
        )
        return RenderedText(text=text, revealed_entity_identifiers=revealed)

    def render_room_line(
        self,
        *,
        context: EpisodeContext,
        room: SceneRoom,
        visible_object_places: frozenset[str],
    ) -> RenderedText:
        """
        :param context: The context of an episode.
        :param room: A room of its scene.
        :param visible_object_places: Places that carry at least one visible object.
        :return: The room line and every identifier it prints.
        """
        furniture = [
            place
            for place in context.scene.furniture
            if place.room_identifier == room.identifier
        ]
        floors_with_objects = [
            floor
            for floor in context.scene.floors
            if floor.room_identifier == room.identifier
            and floor.identifier in visible_object_places
        ]
        rendered_entries = tuple(
            self.render_place_entry(context=context, place=place)
            for place in (*furniture, *floors_with_objects)
        )
        text = (
            f"{room.identifier}: {', '.join(entry.text for entry in rendered_entries)}"
            if rendered_entries
            else room.identifier
        )
        revealed = frozenset(
            (
                room.identifier,
                *(
                    identifier
                    for entry in rendered_entries
                    for identifier in entry.revealed_entity_identifiers
                ),
            )
        )
        return RenderedText(text=text, revealed_entity_identifiers=revealed)

    @staticmethod
    def render_place_entry(
        *, context: EpisodeContext, place: ScenePlace
    ) -> RenderedText:
        """
        :param context: The context of an episode.
        :param place: A piece of furniture or a floor of its scene.
        :return: The place entry and every identifier it prints.
        """
        entry = place.identifier
        if place.identifier in context.scene.openable_place_identifiers:
            is_open = place.identifier in context.map_state.open_containers
            entry = f"{entry} [{'open' if is_open else 'closed'}]"
        objects = [
            scene_object.identifier
            for scene_object in context.visible_objects
            if scene_object.place_identifier == place.identifier
        ]
        text = f"{entry} ({', '.join(objects)})" if objects else entry
        return RenderedText(
            text=text,
            revealed_entity_identifiers=frozenset((place.identifier, *objects)),
        )
