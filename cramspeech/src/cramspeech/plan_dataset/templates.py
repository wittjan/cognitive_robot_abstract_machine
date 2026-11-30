"""
The command templates: each writes one spoken command for a map, together with the plan
that carries it out and the goals the plan must reach.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from random import Random

from krrood.entity_query_language.verbalization.morphology import (
    indefinite_article,
    is_plural,
)
from krrood.entity_query_language.verbalization.vocabulary.countability import (
    NounCountability,
)
from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty

from cramspeech.plan_dataset.plan_language import (
    CommandPlan,
    GiveStep,
    NavigateToLocationStep,
    NavigateToPersonStep,
    PersonName,
    PickUpStep,
    PlanKeyword,
)
from cramspeech.plan_dataset.scene import RoomKind, ScenePlace, SceneRoom
from cramspeech.plan_dataset.state import EpisodeContext
from cramspeech.plan_dataset.verifier import GoalSpecification


# %% vocabulary
class CommandKind(StrEnum):
    """
    The kinds of commands of the official GPSR command generator that a template writes.
    """

    GO_TO_LOCATION = "go_to_location"
    """
    Go to a room or a place.
    """

    BRING_ME_OBJECT_FROM_PLACEMENT = "bring_me_object_from_placement"
    """
    Bring the operator an object that lies on a piece of furniture.
    """


class UtteranceStyle(StrEnum):
    """
    How a command is worded.
    """

    OFFICIAL = "official"
    """
    The wording of the official command generator.
    """


@dataclass(frozen=True, kw_only=True)
class WrittenCommand:
    """
    A command a template wrote.
    """

    instruction: str
    """
    What the operator says.
    """

    plan: CommandPlan
    """
    The steps that carry the command out.
    """

    goals: tuple[GoalSpecification, ...]
    """
    What the plan must achieve.
    """

    referenced_entity_identifiers: frozenset[str]
    """
    The identifiers of the rooms, places and objects the command names.
    """


# %% templates
@dataclass(kw_only=True)
class CommandTemplate(ABC):
    """
    One kind of command, which it words and plans for a map.
    """

    @classproperty
    @abstractmethod
    def kind(cls) -> CommandKind:
        """
        The kind of command this template writes.
        """

    @classproperty
    @abstractmethod
    def phrasings(cls) -> dict[UtteranceStyle, tuple[str, ...]]:
        """
        The sentences of the command in each style, with the words of the map left as
        named blanks.
        """

    @abstractmethod
    def is_feasible(self, *, context: EpisodeContext) -> bool:
        """
        :param context: The context of an episode.
        :return: Whether this kind of command can be written in the context.
        """

    @abstractmethod
    def write_command(
        self,
        *,
        context: EpisodeContext,
        utterance_style: UtteranceStyle,
        random_number_generator: Random,
    ) -> WrittenCommand:
        """
        :param context: The context of an episode in which the template is feasible.
        :param utterance_style: How to word the command.
        :param random_number_generator: Chooses the entities and the sentence.
        :return: A command of this kind.
        """

    @staticmethod
    def write_indefinite_noun_phrase(*, label: str) -> str:
        """
        :param label: The words for a thing.
        :return: The label with the article it takes, or alone if it is uncountable or
            plural.
        """
        head_noun = label.split()[-1]
        if NounCountability().is_uncountable(noun=head_noun) or is_plural(head_noun):
            return label
        return f"{indefinite_article(label)} {label}"


@dataclass(kw_only=True)
class GoToLocationTemplate(CommandTemplate):
    """
    Go to a room or a piece of furniture.
    """

    @classproperty
    def kind(cls) -> CommandKind:
        return CommandKind.GO_TO_LOCATION

    @classproperty
    def phrasings(cls) -> dict[UtteranceStyle, tuple[str, ...]]:
        return {
            UtteranceStyle.OFFICIAL: (
                "Go to the {location}",
                "Navigate to the {location}",
            )
        }

    @staticmethod
    def find_destinations(
        *, context: EpisodeContext
    ) -> tuple[SceneRoom | ScenePlace, ...]:
        """
        :param context: The context of an episode.
        :return: The uniquely labelled rooms and furniture the robot is not already at,
            omitting the synthetic room of a map that had none.
        """
        rooms = tuple(
            room
            for room in context.scene.uniquely_labelled_rooms
            if room.kind is not RoomKind.APARTMENT
            and room.identifier != context.map_state.robot_location
        )
        furniture = tuple(
            place
            for place in context.scene.uniquely_labelled_furniture
            if place.identifier != context.map_state.robot_location
        )
        return (*rooms, *furniture)

    def is_feasible(self, *, context: EpisodeContext) -> bool:
        return bool(self.find_destinations(context=context))

    def write_command(
        self,
        *,
        context: EpisodeContext,
        utterance_style: UtteranceStyle,
        random_number_generator: Random,
    ) -> WrittenCommand:
        destination = random_number_generator.choice(
            self.find_destinations(context=context)
        )
        phrasing = random_number_generator.choice(self.phrasings[utterance_style])
        return WrittenCommand(
            instruction=phrasing.format(location=destination.label),
            plan=CommandPlan(
                steps=(NavigateToLocationStep(location_name=destination.identifier),)
            ),
            goals=(
                GoalSpecification(
                    action=NavigateToLocationStep,
                    accepted_arguments={
                        PlanKeyword.LOCATION_NAME: frozenset({destination.identifier})
                    },
                ),
            ),
            referenced_entity_identifiers=frozenset({destination.identifier}),
        )


@dataclass(kw_only=True)
class BringMeObjectFromPlacementTemplate(CommandTemplate):
    """
    Bring the operator an object that the map shows on a piece of furniture.
    """

    @classproperty
    def kind(cls) -> CommandKind:
        return CommandKind.BRING_ME_OBJECT_FROM_PLACEMENT

    @classproperty
    def phrasings(cls) -> dict[UtteranceStyle, tuple[str, ...]]:
        return {
            UtteranceStyle.OFFICIAL: (
                "Bring me {object_phrase} from the {location}",
                "Give me {object_phrase} from the {location}",
            )
        }

    @staticmethod
    def find_furniture_with_visible_objects(
        *, context: EpisodeContext
    ) -> tuple[ScenePlace, ...]:
        """
        :param context: The context of an episode.
        :return: The furniture whose label is unique in the map and that the map shows
            an object on.
        """
        place_identifiers = {
            scene_object.place_identifier for scene_object in context.visible_objects
        }
        return tuple(
            place
            for place in context.scene.uniquely_labelled_furniture
            if place.identifier in place_identifiers
        )

    def is_feasible(self, *, context: EpisodeContext) -> bool:
        return bool(self.find_furniture_with_visible_objects(context=context))

    def write_command(
        self,
        *,
        context: EpisodeContext,
        utterance_style: UtteranceStyle,
        random_number_generator: Random,
    ) -> WrittenCommand:
        place = random_number_generator.choice(
            self.find_furniture_with_visible_objects(context=context)
        )
        objects_on_place = [
            scene_object
            for scene_object in context.visible_objects
            if scene_object.place_identifier == place.identifier
        ]
        wanted = random_number_generator.choice(objects_on_place)
        matching_objects = tuple(
            scene_object
            for scene_object in objects_on_place
            if scene_object.label == wanted.label
        )
        chosen = matching_objects[0]
        phrasing = random_number_generator.choice(self.phrasings[utterance_style])
        return WrittenCommand(
            instruction=phrasing.format(
                object_phrase=self.write_indefinite_noun_phrase(label=wanted.label),
                location=place.label,
            ),
            plan=CommandPlan(
                steps=(
                    NavigateToLocationStep(location_name=place.identifier),
                    PickUpStep(object_name=chosen.identifier),
                    NavigateToPersonStep(person_name=PersonName.OPERATOR),
                    GiveStep(
                        object_name=chosen.identifier, person_name=PersonName.OPERATOR
                    ),
                )
            ),
            goals=(
                GoalSpecification(
                    action=GiveStep,
                    accepted_arguments={
                        PlanKeyword.OBJECT_NAME: frozenset(
                            scene_object.identifier for scene_object in matching_objects
                        ),
                        PlanKeyword.PERSON_NAME: frozenset({PersonName.OPERATOR}),
                    },
                ),
            ),
            referenced_entity_identifiers=frozenset(
                {place.identifier, chosen.identifier}
            ),
        )


# %% registry
class CommandTemplateRegistry:
    """
    Every command template the generator draws from.
    """

    @classproperty
    @memoize
    def templates(cls) -> tuple[CommandTemplate, ...]:
        """
        The templates, in the order they are tried.
        """
        return (GoToLocationTemplate(), BringMeObjectFromPlacementTemplate())
