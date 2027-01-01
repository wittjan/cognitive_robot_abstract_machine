"""
Infers where an object that the robot does not see probably is, from the household
knowledge and from what the robot sees.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from krrood.entity_query_language.factories import (
    contains,
    entity,
    not_,
    variable_from,
)
from krrood.entity_query_language.query.query import Entity
from typing_extensions import TYPE_CHECKING, Sequence

from cramspeech.planning_core.household_knowledge import HouseholdKnowledge

if TYPE_CHECKING:
    from cramspeech.planning_core.eql import ItemView, PlaceView


# %% conclusions
class PlaceEvidence(StrEnum):
    """
    What speaks for an object being at a place, the strongest first.
    """

    USUAL_PLACE = "usual_place"
    """
    Objects of this kind are kept in such furniture.
    """

    SUITED_PLACE = "suited_place"
    """
    Nothing known about the object or the furniture speaks against the place.
    """

    USUAL_ROOM = "usual_room"
    """
    Objects of this kind are used in the room of the place.
    """

    SIMILAR_OBJECT_IN_ROOM = "similar_object_in_room"
    """
    The robot sees an object of the same kind in the room of the place.
    """


@dataclass(frozen=True, kw_only=True)
class PlaceAssessment:
    """
    How likely an object is at one place, with the reasons.
    """

    place_identifier: str
    """
    The name plans use for the place.
    """

    evidence: frozenset[PlaceEvidence]
    """
    What speaks for the place.
    """

    @property
    def is_suited(self) -> bool:
        """
        Whether it is worth looking for the object there, or putting it there.
        """
        return PlaceEvidence.SUITED_PLACE in self.evidence

    @property
    def missing_evidence(self) -> tuple[bool, ...]:
        """
        For each evidence from the strongest on, whether the place lacks it, which sorts
        the likeliest place first.
        """
        return tuple(evidence not in self.evidence for evidence in PlaceEvidence)


# %% reasoner
@dataclass(frozen=True, kw_only=True)
class PlaceReasoner:
    """
    Ranks places by what speaks for an object being there. Each evidence is one query of
    the entity query language.
    """

    knowledge: HouseholdKnowledge = field(
        default_factory=HouseholdKnowledge.from_resource
    )
    """
    The general facts.
    """

    compared_kind_count: int = 2
    """
    By how many of its narrowest kinds an object counts as similar to one the robot
    sees.
    """

    def rank_places(
        self,
        *,
        kinds: Sequence[str],
        places: Sequence[PlaceView],
        visible_items: Sequence[ItemView],
    ) -> tuple[PlaceAssessment, ...]:
        """
        :param kinds: The kinds of the object in lower case, the narrowest first.
        :param places: The places it may be at.
        :param visible_items: The objects the robot sees.
        :return: Every place, the likeliest first, and equally likely ones in the given
            order.
        """
        queries = self.create_evidence_queries(
            kinds=kinds, places=places, visible_items=visible_items
        )
        supported_places = {
            evidence: {place.identifier for place in query.tolist()}
            for evidence, query in queries.items()
        }
        return tuple(
            sorted(
                (
                    PlaceAssessment(
                        place_identifier=place.identifier,
                        evidence=frozenset(
                            evidence
                            for evidence, identifiers in supported_places.items()
                            if place.identifier in identifiers
                        ),
                    )
                    for place in places
                ),
                key=lambda assessment: assessment.missing_evidence,
            )
        )

    def create_evidence_queries(
        self,
        *,
        kinds: Sequence[str],
        places: Sequence[PlaceView],
        visible_items: Sequence[ItemView],
    ) -> dict[PlaceEvidence, Entity]:
        """
        :param kinds: The kinds of the object in lower case, the narrowest first.
        :param places: The places it may be at.
        :param visible_items: The objects the robot sees.
        :return: For each evidence, the query for the places it speaks for.
        """
        place = variable_from(places)
        item = variable_from(visible_items)
        usual_places = self.knowledge.find_usual_places(kinds=kinds)
        is_usual_place = contains(usual_places, place.label)
        similar_kind = variable_from(kinds[: self.compared_kind_count])
        return {
            PlaceEvidence.USUAL_PLACE: entity(place).where(is_usual_place),
            PlaceEvidence.SUITED_PLACE: entity(place).where(
                is_usual_place
                if usual_places
                else not_(contains(self.knowledge.special_places, place.label))
            ),
            PlaceEvidence.USUAL_ROOM: entity(place).where(
                contains(self.knowledge.find_usual_rooms(kinds=kinds), place.room.kind)
            ),
            PlaceEvidence.SIMILAR_OBJECT_IN_ROOM: entity(place).where(
                item.room.identifier == place.room.identifier,
                contains(item.names, similar_kind),
            ),
        }
