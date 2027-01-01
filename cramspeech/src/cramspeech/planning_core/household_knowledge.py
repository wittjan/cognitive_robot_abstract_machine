"""
What is generally true about household objects, whatever the robot has seen: their kinds
and the furniture and rooms they are usually kept in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any, Sequence

from cramspeech.planning_core.world import RoomKind


# %% knowledge file
class KnowledgeResourcePath(PathEnumeration):
    """
    The data files of the household knowledge.
    """

    HOUSEHOLD_KNOWLEDGE = (
        Path(__file__).parent / "resources" / "household_knowledge.json"
    )
    """
    The facts :class:`HouseholdKnowledge` holds.
    """


class KnowledgeKey(StrEnum):
    """
    The keys of the knowledge file.
    """

    BROADER_KINDS = "broader_kinds"
    """
    Sets :attr:`HouseholdKnowledge.broader_kinds`.
    """

    USUAL_PLACES = "usual_places"
    """
    Sets :attr:`HouseholdKnowledge.usual_places`.
    """

    SPECIAL_PLACES = "special_places"
    """
    Sets :attr:`HouseholdKnowledge.special_places`.
    """

    USUAL_ROOMS = "usual_rooms"
    """
    Sets :attr:`HouseholdKnowledge.usual_rooms`.
    """


# %% facts
@dataclass(frozen=True, kw_only=True)
class HouseholdKnowledge:
    """
    Facts about kinds of household objects, in the words a person uses for them.

    A fact about a kind holds for every narrower kind without a fact of its own.
    """

    broader_kinds: dict[str, tuple[str, ...]]
    """
    The more general kinds each kind of object belongs to, the closest first.
    """

    usual_places: dict[str, tuple[str, ...]]
    """
    The furniture that opens and that the objects of a kind are kept in.
    """

    special_places: frozenset[str]
    """
    The furniture that holds only the objects it is a usual place of.
    """

    usual_rooms: dict[str, tuple[RoomKind, ...]]
    """
    The rooms the objects of a kind are used in.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> HouseholdKnowledge:
        """
        :param data: The content of the knowledge file.
        :return: The facts.
        """
        return cls(
            broader_kinds={
                kind: tuple(broader)
                for kind, broader in data[KnowledgeKey.BROADER_KINDS].items()
            },
            usual_places={
                kind: tuple(places)
                for kind, places in data[KnowledgeKey.USUAL_PLACES].items()
            },
            special_places=frozenset(data[KnowledgeKey.SPECIAL_PLACES]),
            usual_rooms={
                kind: tuple(map(RoomKind, rooms))
                for kind, rooms in data[KnowledgeKey.USUAL_ROOMS].items()
            },
        )

    @classmethod
    def from_resource(cls) -> HouseholdKnowledge:
        """
        :return: The facts of the knowledge file of this package.
        """
        return cls.from_json(
            data=json.loads(KnowledgeResourcePath.HOUSEHOLD_KNOWLEDGE.read_text())
        )

    def find_kinds(self, *, word: str) -> tuple[str, ...]:
        """
        :param word: A word for an object, in lower case.
        :return: The word and every more general kind, the narrowest first.
        """
        return word, *self.broader_kinds.get(word, ())

    def find_usual_places(self, *, kinds: Sequence[str]) -> tuple[str, ...]:
        """
        :param kinds: The kinds of an object, the narrowest first.
        :return: The furniture it is kept in, or none if no fact says so.
        """
        return next(
            (self.usual_places[kind] for kind in kinds if kind in self.usual_places),
            (),
        )

    def find_usual_rooms(self, *, kinds: Sequence[str]) -> tuple[RoomKind, ...]:
        """
        :param kinds: The kinds of an object, the narrowest first.
        :return: The rooms it is used in, or none if no fact says so.
        """
        return next(
            (self.usual_rooms[kind] for kind in kinds if kind in self.usual_rooms),
            (),
        )
