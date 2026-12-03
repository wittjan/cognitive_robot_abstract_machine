"""
The command templates of the official GPSR command generator. A template writes one part
of a spoken command and the plan steps that carry it out, and
leaves a focus, such as a found person, that the follow-up part acts on.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field, replace
from enum import Enum, StrEnum
from functools import cached_property
from random import Random

from krrood.entity_query_language.verbalization.morphology import (
    ensure_plural,
    indefinite_article,
    is_plural,
)
from krrood.entity_query_language.verbalization.vocabulary.countability import (
    NounCountability,
)
from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cutlery,
    Fruit,
    TrashCan,
    Vegetable,
)
from typing_extensions import Generic, Hashable, Sequence, TypeVar

from cramspeech.plan_dataset.plan_language import (
    CloseStep,
    CommandPlan,
    CountObjectsStep,
    CountPeopleStep,
    FindObjectStep,
    FindOutStep,
    FindPersonStep,
    FollowStep,
    GiveStep,
    GuideStep,
    NavigateToLocationStep,
    NavigateToPersonStep,
    ObjectSuperlative,
    OpenStep,
    PersonFeature,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanKeyword,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.plan_dataset.scene import (
    DescriptorObjectWord,
    EntityNamer,
    RoomKind,
    SceneEntity,
    SceneObject,
    ScenePlace,
    SceneRoom,
)
from cramspeech.plan_dataset.state import (
    ClothingItem,
    Color,
    DescriptorPersonWord,
    EpisodeContext,
    GeneralPurposeServiceRobotState,
    PersonState,
)


# %% vocabulary
class CommandKind(StrEnum):
    """
    The templates and follow-ups of the official GPSR command generator, named as it
    names them, and the commands of the training instructions it lacks.
    """

    GO_TO_LOCATION = "goToLoc"
    """
    Go to a room or a piece of furniture, then do something there.
    """

    TAKE_OBJECT_FROM_PLACEMENT = "takeObjFromPlcmt"
    """
    Take an object from a piece of furniture, then do something with it.
    """

    FIND_PERSON_IN_ROOM = "findPrsInRoom"
    """
    Find a person described by gesture or posture in a room.
    """

    FIND_OBJECT_IN_ROOM = "findObjInRoom"
    """
    Find an object in a room, then do something with it.
    """

    MEET_PERSON_IN_ROOM = "meetPrsAtBeac"
    """
    Meet a person by name in a room.
    """

    COUNT_OBJECTS_ON_PLACEMENT = "countObjOnPlcmt"
    """
    Tell the operator how many objects of a category lie on a piece of furniture.
    """

    COUNT_PEOPLE_IN_ROOM = "countPrsInRoom"
    """
    Tell the operator how many people of a gesture or posture are in a room.
    """

    TELL_PERSON_INFORMATION_AT_LOCATION = "tellPrsInfoInLoc"
    """
    Tell the operator the name, pose or gesture of the person at a location.
    """

    TELL_OBJECT_PROPERTY_ON_PLACEMENT = "tellObjPropOnPlcmt"
    """
    Tell the operator which object on a piece of furniture is the biggest or alike.
    """

    TALK_TO_GESTURING_PERSON_IN_ROOM = "talkInfoToGestPrsInRoom"
    """
    Tell a fact to a person described by gesture in a room.
    """

    FOLLOW_NAMED_PERSON_FROM_LOCATION_TO_ROOM = "followNameFromBeacToRoom"
    """
    Follow a person by name from a piece of furniture to a room.
    """

    GUIDE_NAMED_PERSON_FROM_LOCATION = "guideNameFromBeacToBeac"
    """
    Guide a person by name from a piece of furniture to a location.
    """

    GUIDE_DESCRIBED_PERSON_FROM_LOCATION = "guidePrsFromBeacToBeac"
    """
    Guide a person described by gesture or posture from a piece of furniture.
    """

    GUIDE_PERSON_BY_CLOTHING_FROM_LOCATION = "guideClothPrsFromBeacToBeac"
    """
    Guide a person described by clothing from a piece of furniture.
    """

    BRING_ME_OBJECT_FROM_PLACEMENT = "bringMeObjFromPlcmt"
    """
    Bring the operator an object from a piece of furniture.
    """

    TELL_CATEGORY_PROPERTY_ON_PLACEMENT = "tellCatPropOnPlcmt"
    """
    Tell the operator which object of a category on a piece of furniture is the
    biggest or alike.
    """

    GREET_PERSON_BY_CLOTHING_IN_ROOM = "greetClothDscInRm"
    """
    Greet a person described by clothing in a room.
    """

    GREET_NAMED_PERSON_IN_ROOM = "greetNameInRm"
    """
    Greet a person by name in a room.
    """

    MEET_PERSON_AT_LOCATION_THEN_FIND_IN_ROOM = "meetNameAtLocThenFindInRm"
    """
    Meet a person by name at a piece of furniture, then find them in the room they
    walked to.
    """

    COUNT_PEOPLE_BY_CLOTHING_IN_ROOM = "countClothPrsInRoom"
    """
    Tell the operator how many people in a room wear clothing of a color.
    """

    TELL_PERSON_INFORMATION_TO_PERSON = "tellPrsInfoAtLocToPrsAtLoc"
    """
    Tell the person at one piece of furniture the name, pose or gesture of the person
    at another.
    """

    FOLLOW_DESCRIBED_PERSON_AT_LOCATION = "followPrsAtLoc"
    """
    Follow a person described by gesture or posture at a location.
    """

    FIND_OBJECT = "findObj"
    """
    Follow-up: find an object where the robot is.
    """

    FIND_DESCRIBED_PERSON = "findPrs"
    """
    Follow-up: find a person described by gesture or posture where the robot is.
    """

    MEET_NAMED_PERSON = "meetName"
    """
    Follow-up: meet a person by name where the robot is.
    """

    PLACE_OBJECT_ON_PLACEMENT = "placeObjOnPlcmt"
    """
    Follow-up: put the held object on a piece of furniture.
    """

    PUT_OBJECT_IN_TRASH = "putObjInTrash"
    """
    Follow-up: throw the held object in the trash.
    """

    DELIVER_OBJECT_TO_ME = "deliverObjToMe"
    """
    Follow-up: give the held object to the operator.
    """

    DELIVER_OBJECT_TO_DESCRIBED_PERSON_IN_ROOM = "deliverObjToPrsInRoom"
    """
    Follow-up: give the held object to a person described by gesture or posture.
    """

    DELIVER_OBJECT_TO_NAMED_PERSON_IN_ROOM = "deliverObjToNameAtBeac"
    """
    Follow-up: give the held object to a person by name.
    """

    TELL_FACT = "talkInfo"
    """
    Follow-up: tell the found person a fact.
    """

    FOLLOW_PERSON = "followPrs"
    """
    Follow-up: follow the found person.
    """

    FOLLOW_PERSON_TO_LOCATION = "followPrsToRoom"
    """
    Follow-up: follow the found person to a location.
    """

    GUIDE_PERSON_TO_LOCATION = "guidePrsToBeacon"
    """
    Follow-up: guide the found person to a location.
    """

    TAKE_OBJECT = "takeObj"
    """
    Follow-up: take the found object, then do something with it.
    """

    OPEN_LOCATION = "open_location"
    """
    Open a piece of furniture.
    """

    CLOSE_LOCATION = "close_location"
    """
    Close a piece of furniture that stands open.
    """

    CARRY_OBJECT_FROM_ROOM_TO_ROOM = "carry_object_from_room_to_room"
    """
    Take an object from one room and carry it to another.
    """

    CARRY_SOMETHING_FROM_ROOM_TO_ROOM = "carry_something_from_room_to_room"
    """
    Take any object from one room and carry it to another.
    """

    ASK_PERSON_IN_ROOM = "ask_person_in_room"
    """
    Ask a person described by gesture or posture in a room a question.
    """

    REPEAT_WITH_OTHER_OBJECT = "second_task_refers_to_first"
    """
    Put an object on a piece of furniture, then do the same with another object.
    """


# %% balance
Choice = TypeVar("Choice", bound=Hashable)


@dataclass(kw_only=True)
class ChoiceBalance(Generic[Choice], SubClassSafeGeneric):
    """
    How often each choice went into a dataset, so that the rarest choices are tried
    first and every choice ends up about as often as its weight asks.
    """

    counts: Counter[Choice] = field(default_factory=Counter)
    """
    How often each choice was made.
    """

    weights: dict[Choice, int] = field(default_factory=dict)
    """
    How many times as often as an unlisted choice each listed choice is wanted.
    """

    def order_rarest_first(
        self, *, options: Sequence[Choice], random_number_generator: Random
    ) -> list[Choice]:
        """
        :param options: The choices to order.
        :param random_number_generator: Breaks ties.
        :return: The options, the ones made least often for their weight first.
        """
        return sorted(
            options,
            key=lambda option: (
                self.counts[option] / self.weights.get(option, 1),
                random_number_generator.random(),
            ),
        )


class UtteranceStyle(StrEnum):
    """
    How a command is worded.
    """

    OFFICIAL = "official"
    """
    The wording of the official command generator, starting with a capital letter.
    """

    TRANSCRIBED_LOWERCASE = "transcribed_lowercase"
    """
    What a speech recognizer writes: lower case without punctuation.
    """


class Verb(Enum):
    """
    The verbs the official command generator says for each action.
    """

    TAKE = ("take", "get", "grasp", "fetch")
    """
    Picking up an object.
    """

    PLACE = ("put", "place")
    """
    Putting an object down.
    """

    DELIVER = ("bring", "give", "deliver")
    """
    Handing over an object.
    """

    BRING = ("bring", "give")
    """
    Bringing the operator an object.
    """

    GO = ("go", "navigate")
    """
    Moving to a room or a piece of furniture.
    """

    FIND = ("find", "locate", "look for")
    """
    Searching for an object or a person.
    """

    TALK = ("tell", "say")
    """
    Saying a fact.
    """

    MEET = ("meet",)
    """
    Meeting a person by name.
    """

    TELL = ("tell",)
    """
    Reporting to someone.
    """

    GREET = ("greet", "salute", "say hello to", "introduce yourself to")
    """
    Saying hello to a person or introducing the robot to them.
    """

    FOLLOW = ("follow",)
    """
    Walking behind a person.
    """

    GUIDE = ("guide", "escort", "take", "lead")
    """
    Leading a person to a location.
    """

    CARRY = ("carry", "bring")
    """
    Taking a held object along to a room.
    """

    ASK = ("ask",)
    """
    Putting a question to a person.
    """


class PersonReference(StrEnum):
    """
    How a command names a person.
    """

    NAME = "name"
    """
    By their name, such as *Charlie*.
    """

    GESTURE = "gesture"
    """
    By what they do, such as *waving person*.
    """

    GESTURE_OR_POSTURE = "gesture_or_posture"
    """
    By what they do or how they hold themselves, such as *lying person*.
    """

    CLOTHING = "clothing"
    """
    By what they wear, such as *person wearing a red jacket*.
    """

    ANYONE = "anyone"
    """
    As the only person at a location, such as *the person at the sofa*.
    """


class Article(StrEnum):
    """
    The articles a command says before a description of a person.
    """

    A = "a"
    """
    Before a person the operator has not singled out yet.
    """

    THE = "the"
    """
    Before a person the words single out.
    """


class SpokenPreposition(StrEnum):
    """
    The prepositions of place that commands say.
    """

    IN = "in"
    """
    Inside a room or a container.
    """

    AT = "at"
    """
    Beside furniture.
    """

    ON = "on"
    """
    On top of furniture.
    """


class Escort(StrEnum):
    """
    How the robot escorts a person.
    """

    FOLLOW = "follow"
    """
    Walk behind the person wherever they go.
    """

    FOLLOW_TO = "follow_to"
    """
    Walk behind the person to a location.
    """

    GUIDE_TO = "guide_to"
    """
    Lead the person to a location.
    """

    @property
    def has_destination(self) -> bool:
        """
        Whether the command names where the escort ends.
        """
        return self is not Escort.FOLLOW

    @property
    def verb(self) -> Verb:
        """
        The verb the command says for the escort.
        """
        return Verb.GUIDE if self is Escort.GUIDE_TO else Verb.FOLLOW

    def write_step(
        self, *, person_argument: str, destination: SceneEntity | None
    ) -> PlanStep:
        """
        :param person_argument: How the plan names the person.
        :param destination: Where the escort ends, or none if it names no end.
        :return: The step that escorts the person.
        """
        if self is Escort.GUIDE_TO and destination is not None:
            return GuideStep(
                person_name=person_argument, destination=destination.identifier
            )
        return FollowStep(
            person_name=person_argument,
            destination=destination.identifier if destination else None,
        )


# %% what a part of a command leaves to the next
@dataclass(frozen=True, kw_only=True)
class Focus:
    """
    What the next part of a command acts on.
    """


@dataclass(frozen=True, kw_only=True)
class NoFocus(Focus):
    """
    Nothing: the command starts here, or ends here.
    """


@dataclass(frozen=True, kw_only=True)
class LocationFocus(Focus):
    """
    The location the robot went to.
    """

    location: str
    """
    The identifier of the room or furniture.
    """


@dataclass(frozen=True, kw_only=True)
class PersonMention:
    """
    A person a command names, and how the plan names them.
    """

    person: PersonState
    """
    The person in the truth.
    """

    location: str
    """
    The identifier of the room or furniture where the words single the person out.
    """

    argument: str
    """
    The name or description the plan passes for the person.
    """

    reference: PersonReference
    """
    How the command names the person.
    """

    @property
    def identifiers(self) -> frozenset[str]:
        """
        The identifiers the mention names: where the person is and who they are.
        """
        return frozenset({self.location, self.person.name})

    def find_steps(self) -> tuple[PlanStep, ...]:
        """
        :return: Going to where the person is and finding them by the plan's words.
        """
        return (
            NavigateToLocationStep(location_name=self.location),
            FindPersonStep(person_descriptor=self.argument),
        )

    def speak(self, *, article: str) -> str:
        """
        :param article: The article a description takes in the sentence.
        :return: The person as the sentence says them.
        """
        if self.reference is PersonReference.NAME:
            return self.argument
        return f"{article} {self.argument}"


@dataclass(frozen=True, kw_only=True)
class PersonFocus(Focus):
    """
    The person the robot found.
    """

    mention: PersonMention
    """
    The found person.
    """


@dataclass(frozen=True, kw_only=True)
class ObjectMention:
    """
    An object a command names, and how the plan names it.
    """

    argument: str
    """
    The identifier or spoken phrase the plan passes for the object.
    """

    object_identifiers: frozenset[str]
    """
    The objects the plan may end up acting on.
    """

    location: str
    """
    The identifier of the location the object was taken from or found at.
    """

    @property
    def identifiers(self) -> frozenset[str]:
        """
        The identifiers the mention names: the location and the objects.
        """
        return frozenset({self.location, *self.object_identifiers})


@dataclass(frozen=True, kw_only=True)
class ObjectFocus(Focus):
    """
    The object the robot found.
    """

    mention: ObjectMention
    """
    The found object.
    """


@dataclass(frozen=True, kw_only=True)
class HeldObjectFocus(Focus):
    """
    The object the robot holds.
    """

    mention: ObjectMention
    """
    The held object.
    """


NeededFocus = TypeVar("NeededFocus", bound=Focus)
LeftFocus = TypeVar("LeftFocus", bound=Focus)
Option = TypeVar("Option")


# %% written parts
@dataclass(frozen=True, kw_only=True)
class CommandPart:
    """
    One part of a spoken command with what it asks the robot to do.
    """

    kind: CommandKind
    """
    The template that wrote the part.
    """

    utterance: str
    """
    What the operator says for the part, ending in the connector to the follow-up if
    there is one.
    """

    steps: tuple[PlanStep, ...]
    """
    The steps that carry the part out.
    """

    next_command_steps: tuple[PlanStep, ...] = ()
    """
    The steps of a second command the part asks for by referring back to the first,
    such as *do the same with a bowl*, or none.
    """

    referenced_entity_identifiers: frozenset[str] = frozenset()
    """
    The identifiers of the rooms, places, objects and people the part names.
    """

    focus: Focus
    """
    What the follow-up part acts on.
    """


@dataclass(frozen=True, kw_only=True)
class WrittenCommand:
    """
    A whole command, written from a main template and its follow-ups.
    """

    instruction: str
    """
    What the operator says.
    """

    plans: tuple[CommandPlan, ...]
    """
    The steps that carry the command out, and those of a command it refers back to.
    """

    referenced_entity_identifiers: frozenset[str]
    """
    The identifiers of the rooms, places, objects and people the command names.
    """

    kinds: tuple[CommandKind, ...]
    """
    The templates that wrote the command, in spoken order.
    """


@dataclass(frozen=True, kw_only=True)
class ContainerAccess:
    """
    The steps around an action on the contents of a piece of furniture.
    """

    opening: tuple[PlanStep, ...]
    """
    The steps before, which open it if it is closed.
    """

    closing: tuple[PlanStep, ...]
    """
    The steps after, which close it again.
    """


@dataclass(frozen=True, kw_only=True)
class FetchedObject:
    """
    The steps that take an object from a piece of furniture into the hand.
    """

    phrase: str
    """
    The words the operator says for the object.
    """

    steps: tuple[PlanStep, ...]
    """
    The steps that end with the object in the hand.
    """

    mention: ObjectMention
    """
    The taken object.
    """


# %% writing commands for a map
@dataclass(kw_only=True)
class CommandWriter:
    """
    Chooses what a command names in one episode from the truth, and writes the steps
    that reach it from what the map shows and the instruction says.
    """

    context: EpisodeContext
    """
    The map of the episode and its states.
    """

    random_number_generator: Random
    """
    Chooses among the options.
    """

    kind_balance: ChoiceBalance[CommandKind] = field(default_factory=ChoiceBalance)
    """
    The command kinds written so far, the rarest of which are written first.
    """

    @classproperty
    @memoize
    def spoken_category_labels(cls) -> frozenset[str]:
        """
        The ontology categories a person names objects by and whose members a listener
        can tell from the object's label.
        """
        return frozenset(
            EntityNamer().name_entity(type_name=category.__name__).label
            for category in (Cutlery, Fruit, Vegetable)
        )

    @classproperty
    @memoize
    def facts(cls) -> dict[str, SayToken]:
        """
        The facts of the official command generator, as spoken, with the token the
        robot says for each.
        """
        return {
            "something about yourself": SayToken.ABOUT_MYSELF,
            "the time": SayToken.TIME,
            "what day is today": SayToken.TODAY,
            "what day is tomorrow": SayToken.TOMORROW,
            "your teams name": SayToken.TEAM_NAME,
            "your teams country": SayToken.TEAM_COUNTRY,
            "your teams affiliation": SayToken.TEAM_AFFILIATION,
            "the day of the week": SayToken.WEEKDAY,
            "the day of the month": SayToken.DAY_OF_MONTH,
        }

    @classproperty
    @memoize
    def questions(cls) -> dict[str, str]:
        """
        The questions an operator asks the robot to put to a person, as spoken, with
        what the robot says.
        """
        return {
            "what their favorite drink is": "What is your favorite drink?",
            "what their favorite food is": "What is your favorite food?",
            "where they come from": "Where do you come from?",
        }

    def choose(self, *, options: Sequence[Option]) -> Option | None:
        """
        :param options: What may be chosen.
        :return: One of the options, or none if there is none.
        """
        if not options:
            return None
        return self.random_number_generator.choice(options)

    def say_verb(self, *, verb: Verb) -> str:
        """
        :param verb: An action.
        :return: One of the words for it.
        """
        return self.random_number_generator.choice(verb.value)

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

    # %% locations
    @cached_property
    def location_phrases(self) -> dict[str, str]:
        """
        The words for every room and piece of furniture a person can name without
        ambiguity, keyed by identifier. Furniture whose label repeats in the map is
        named with its room, such as *chair in the kitchen*, if nothing else in that
        room shares the label.
        """
        scene = self.context.scene
        rooms = {
            room.identifier: room.label
            for room in scene.rooms
            if room.kind is not RoomKind.APARTMENT
            and scene.label_counts[room.label] == 1
        }
        furniture = {}
        for place in scene.furniture:
            same_label_in_room = [
                entity
                for entity in (*scene.furniture, *scene.objects)
                if entity.label == place.label
                and self.location_rooms[
                    entity.place_identifier
                    if isinstance(entity, SceneObject)
                    else entity.identifier
                ]
                == place.room_identifier
            ]
            if scene.label_counts[place.label] == 1:
                furniture[place.identifier] = place.label
            elif place.room_identifier in rooms and len(same_label_in_room) == 1:
                furniture[place.identifier] = (
                    f"{place.label} in the {rooms[place.room_identifier]}"
                )
        return rooms | furniture

    @cached_property
    def spoken_rooms(self) -> tuple[SceneRoom, ...]:
        """
        The rooms a person can name.
        """
        return tuple(
            room
            for room in self.context.scene.rooms
            if room.identifier in self.location_phrases
        )

    @cached_property
    def spoken_furniture(self) -> tuple[ScenePlace, ...]:
        """
        The furniture a person can name.
        """
        return tuple(
            place
            for place in self.context.scene.furniture
            if place.identifier in self.location_phrases
        )

    @cached_property
    def spoken_locations(self) -> tuple[SceneEntity, ...]:
        """
        The rooms and furniture a person can name.
        """
        return (*self.spoken_rooms, *self.spoken_furniture)

    @property
    def location_rooms(self) -> dict[str, str]:
        """
        The identifier of the room of every location, keyed by the location.
        """
        return self.context.scene.location_rooms

    def is_closed(self, *, location: str) -> bool:
        """
        :param location: The identifier of a location.
        :return: Whether it is furniture that opens and is closed.
        """
        return (
            location in self.context.scene.openable_place_identifiers
            and location not in self.context.truth_state.open_containers
        )

    @cached_property
    def placement_furniture(self) -> tuple[ScenePlace, ...]:
        """
        The furniture a person can name and put an object on without opening it.
        """
        return tuple(
            place
            for place in self.spoken_furniture
            if place.identifier
            in self.context.scene.supporting_surface_place_identifiers
            and not self.is_closed(location=place.identifier)
        )

    @cached_property
    def trash_cans(self) -> tuple[ScenePlace, ...]:
        """
        The trash cans of the map.
        """
        label = EntityNamer().name_entity(type_name=TrashCan.__name__).label
        return tuple(
            place for place in self.context.scene.furniture if place.label == label
        )

    def escort_destinations(self, *, location: str) -> tuple[SceneEntity, ...]:
        """
        :param location: Where a person is.
        :return: The rooms, and the furniture people stay at, that a person can name
            outside the room of the location.
        """
        return tuple(
            destination
            for destination in self.spoken_locations
            if self.location_rooms[destination.identifier]
            != self.location_rooms[location]
            and (
                isinstance(destination, SceneRoom)
                or destination.identifier in self.context.scene.person_place_identifiers
            )
        )

    def describe_destination(self, *, destination: SceneEntity | None) -> str:
        """
        :param destination: Where an escort ends, or none if the command names no end.
        :return: The words for the end after the verb and the person, such as *to the
            kitchen*, starting with a space, or nothing.
        """
        if destination is None:
            return ""
        return f" to the {self.location_phrases[destination.identifier]}"

    def destination_identifiers(
        self, *, destination: SceneEntity | None
    ) -> frozenset[str]:
        """
        :param destination: Where an escort ends, or none if the command names no end.
        :return: The destination and its room, where the escorted person then is.
        """
        if destination is None:
            return frozenset()
        return frozenset(
            {destination.identifier, self.location_rooms[destination.identifier]}
        )

    def describe_whereabouts(self, *, location: str) -> str:
        """
        :param location: The identifier of a room or furniture.
        :return: Where something is, such as *in the kitchen* or *at the sofa*.
        """
        preposition = (
            SpokenPreposition.IN
            if self.location_rooms[location] == location
            else SpokenPreposition.AT
        )
        return f"{preposition} the {self.location_phrases[location]}"

    def describe_surface(self, *, place: str) -> str:
        """
        :param place: The identifier of furniture objects lie on or in.
        :return: The furniture with its preposition, such as *on the table* or *in the
            fridge*.
        """
        preposition = (
            SpokenPreposition.IN
            if place in self.context.scene.openable_place_identifiers
            else SpokenPreposition.ON
        )
        return f"{preposition} the {self.location_phrases[place]}"

    def access_container(self, *, location: str) -> ContainerAccess:
        """
        :param location: The furniture the robot acts on the contents of.
        :return: The steps that open it before and close it after, if it is closed.
        """
        if not self.is_closed(location=location):
            return ContainerAccess(opening=(), closing=())
        return ContainerAccess(
            opening=(OpenStep(location_name=location),),
            closing=(CloseStep(location_name=location),),
        )

    # %% people
    def match_people(
        self, *, descriptor: str, location: str
    ) -> tuple[PersonState, ...]:
        """
        :param descriptor: A name or description of people.
        :param location: Where the robot looks.
        :return: The people the robot finds there for the words.
        """
        return tuple(
            person
            for person in self.people_at(location=location)
            if person.matches_descriptor(descriptor=descriptor)
        )

    def people_at(self, *, location: str) -> tuple[PersonState, ...]:
        """
        :param location: Where the robot looks.
        :return: The people the robot sees there.
        """
        return replace(self.context.truth_state, robot_location=location).people_seen(
            scene=self.context.scene
        )

    def describe_person(
        self, *, person: PersonState, reference: PersonReference
    ) -> tuple[str, ...]:
        """
        :param person: A guest.
        :param reference: How to name them.
        :return: The words that name the person in that way.
        """
        if reference is PersonReference.NAME:
            return (person.name.capitalize(),)
        if reference is PersonReference.ANYONE:
            return (DescriptorPersonWord.PERSON,)
        if reference is PersonReference.CLOTHING:
            if person.clothing_color is None or person.clothing_item is None:
                return ()
            return (
                PersonState.describe_clothing(
                    color=person.clothing_color, item=person.clothing_item
                ).singular,
            )
        descriptions = [PersonState.gesture_descriptions.get(person.gesture)]
        if (
            reference is PersonReference.GESTURE_OR_POSTURE
            and person.posture is not None
        ):
            descriptions.append(PersonState.posture_descriptions[person.posture])
        return tuple(
            description.singular
            for description in descriptions
            if description is not None
        )

    def mention_guests(
        self,
        *,
        locations: Sequence[SceneEntity],
        reference: PersonReference,
        walking: bool = False,
    ) -> tuple[PersonMention, ...]:
        """
        :param locations: Where the robot may look for a guest.
        :param reference: How the command names the guest.
        :param walking: Whether the guest walks to another room once met.
        :return: The guests the words single out at one of the locations. Naming
            anyone singles out only a guest who is alone there, the operator counted.
        """
        return tuple(
            PersonMention(
                person=person,
                location=location.identifier,
                argument=argument,
                reference=reference,
            )
            for location in locations
            for person in self.context.truth_state.people
            if person.name != PersonName.OPERATOR
            and (person.location_after_meeting is not None) == walking
            for argument in self.describe_person(person=person, reference=reference)
            if (
                self.people_at(location=location.identifier)
                if reference is PersonReference.ANYONE
                else self.match_people(
                    descriptor=argument, location=location.identifier
                )
            )
            == (person,)
        )

    # %% objects
    def match_objects(
        self, *, phrase: str, location: str, state: GeneralPurposeServiceRobotState
    ) -> tuple[SceneObject, ...]:
        """
        :param phrase: Spoken words for objects.
        :param location: Where the robot looks.
        :param state: What is true while it looks.
        :return: The objects the robot finds there for the words.
        """
        if location in self.context.scene.openable_place_identifiers and (
            location not in state.open_containers
        ):
            return ()
        return tuple(
            scene_object
            for scene_object in replace(state, robot_location=location).objects_seen(
                scene=self.context.scene
            )
            if scene_object.matches_words(words=phrase)
        )

    def opened_truth(self, *, location: str) -> GeneralPurposeServiceRobotState:
        """
        :param location: The identifier of furniture.
        :return: The truth with that furniture open, if it opens.
        """
        truth_state = self.context.truth_state
        return replace(
            truth_state, open_containers=truth_state.open_containers | {location}
        )

    def object_words(
        self,
        *,
        location: str,
        state: GeneralPurposeServiceRobotState,
        with_label: bool,
        with_category: bool,
    ) -> list[str]:
        """
        :param location: Where the robot looks.
        :param state: What is true while it looks.
        :param with_label: Whether to name an object by its label.
        :param with_category: Whether to name an object by a category a person says.
        :return: The distinct words that name an object there, sorted.
        """
        words = set()
        for scene_object in self.match_objects(
            phrase=DescriptorObjectWord.OBJECT, location=location, state=state
        ):
            if with_label:
                words.add(scene_object.label)
            if with_category:
                words.update(
                    label.replace("_", " ")
                    for label in scene_object.category_labels
                    if label.replace("_", " ") in self.spoken_category_labels
                )
        return sorted(words)

    def match_objects_off_the_floor(
        self, *, phrase: str, location: str, state: GeneralPurposeServiceRobotState
    ) -> tuple[SceneObject, ...]:
        """
        :param phrase: The words for an object.
        :param location: Where the robot looks.
        :param state: What is true while it looks.
        :return: The objects the robot sees there for the words, or none if one of them
            lies on a floor, since no command takes an object off the floor.
        """
        matches = self.match_objects(phrase=phrase, location=location, state=state)
        floors = {floor.identifier for floor in self.context.scene.floors}
        if any(state.object_locations[match.identifier] in floors for match in matches):
            return ()
        return matches

    def choose_object_to_find(self, *, location: str) -> ObjectMention | None:
        """
        :param location: Where the robot searches.
        :return: The words for an object the robot sees there off the floor, with the
            objects a search may find for them, or none if it sees no such object.
        """
        truth_state = self.context.truth_state
        mentions = []
        for phrase in self.object_words(
            location=location, state=truth_state, with_label=True, with_category=True
        ):
            matches = self.match_objects_off_the_floor(
                phrase=phrase, location=location, state=truth_state
            )
            if not matches:
                continue
            mentions.append(
                ObjectMention(
                    argument=phrase,
                    object_identifiers=frozenset(match.identifier for match in matches),
                    location=location,
                )
            )
        return self.choose(options=mentions)

    def write_fetch(
        self, *, location: SceneEntity, phrase: str
    ) -> FetchedObject | None:
        """
        :param location: The room or furniture the operator names.
        :param phrase: The words for the object the operator wants.
        :return: The steps that take such an object, by identifier if the map lists one
            there, the first listed, else by searching for the words, or none if the
            map's first such object is not truly where the map lists it or there is
            none.
        """
        truth_state = self.context.truth_state
        matches = self.match_objects_off_the_floor(
            phrase=phrase,
            location=location.identifier,
            state=self.opened_truth(location=location.identifier),
        )
        if not matches:
            return None
        object_identifiers = frozenset(match.identifier for match in matches)
        listed = [
            scene_object
            for scene_object in self.context.listed_objects
            if location.identifier
            in (
                place := self.context.map_state.object_locations[
                    scene_object.identifier
                ],
                self.location_rooms[place],
            )
            and scene_object.matches_words(words=phrase)
        ]
        if listed:
            first = listed[0].identifier
            place = self.context.map_state.object_locations[first]
            if first not in object_identifiers or (
                truth_state.object_locations[first] != place
            ):
                return None
            return FetchedObject(
                phrase=phrase,
                steps=(
                    NavigateToLocationStep(location_name=place),
                    PickUpStep(object_name=first),
                ),
                mention=ObjectMention(
                    argument=first,
                    object_identifiers=object_identifiers,
                    location=place,
                ),
            )
        access = self.access_container(location=location.identifier)
        return FetchedObject(
            phrase=phrase,
            steps=(
                NavigateToLocationStep(location_name=location.identifier),
                *access.opening,
                FindObjectStep(object_name=phrase),
                PickUpStep(object_name=phrase),
                *access.closing,
            ),
            mention=ObjectMention(
                argument=phrase,
                object_identifiers=object_identifiers,
                location=location.identifier,
            ),
        )

    def fetch_options(
        self, *, locations: Sequence[SceneEntity], with_label: bool, with_category: bool
    ) -> list[FetchedObject]:
        """
        :param locations: The rooms or furniture the operator may name.
        :param with_label: Whether an object may be named by its label.
        :param with_category: Whether an object may be named by its category.
        :return: Every way to take an object the operator names at one of the
            locations.
        """
        return [
            fetch
            for location in locations
            for phrase in self.object_words(
                location=location.identifier,
                state=self.opened_truth(location=location.identifier),
                with_label=with_label,
                with_category=with_category,
            )
            if (fetch := self.write_fetch(location=location, phrase=phrase)) is not None
        ]

    def choose_fetch(
        self, *, with_label: bool, with_category: bool
    ) -> FetchedObject | None:
        """
        :param with_label: Whether the object may be named by its label.
        :param with_category: Whether the object may be named by its category.
        :return: How to take an object the operator names on a piece of furniture,
            or none if no object can be taken.
        """
        return self.choose(
            options=self.fetch_options(
                locations=self.spoken_furniture,
                with_label=with_label,
                with_category=with_category,
            )
        )


# %% templates
@dataclass(kw_only=True)
class CommandTemplate(Generic[NeededFocus, LeftFocus], SubClassSafeGeneric, ABC):
    """
    Writes one part of a command. It acts on the focus its first type parameter names,
    and leaves the focus its second names to the follow-up part.
    """

    kind: CommandKind
    """
    The template of the official command generator this one writes.
    """

    @classproperty
    def needed_focus_type(cls) -> type[Focus]:
        """
        The focus the template acts on.
        """
        return cls.get_type_of_generic_parameter(parameter=NeededFocus)

    @classproperty
    def left_focus_type(cls) -> type[Focus]:
        """
        The focus the template leaves to the follow-up.
        """
        return cls.get_type_of_generic_parameter(parameter=LeftFocus)

    @abstractmethod
    def write_part(
        self, *, writer: CommandWriter, focus: NeededFocus
    ) -> CommandPart | None:
        """
        :param writer: Chooses what the part names.
        :param focus: What the part acts on.
        :return: The part, or none if the map offers nothing it can name.
        """

    @staticmethod
    def report_steps() -> tuple[PlanStep, ...]:
        """
        :return: Going back to the operator and saying the result.
        """
        return (
            NavigateToPersonStep(person_name=PersonName.OPERATOR),
            SayStep(text=SayToken.RESULT),
        )


# %% going somewhere
@dataclass(kw_only=True)
class GoToLocationTemplate(CommandTemplate[NoFocus, LocationFocus]):
    """
    Go to a room or a piece of furniture, then do something there.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        # The rarest follow-up is chosen before the location, since far more locations
        # hold objects than guests.
        for follow_up in CommandTemplateRegistry.templates_needing(
            focus_type=LocationFocus, writer=writer
        ):
            location = writer.choose(
                options=[
                    location
                    for location in writer.spoken_locations
                    if follow_up.write_part(
                        writer=writer, focus=LocationFocus(location=location.identifier)
                    )
                    is not None
                ]
            )
            if location is not None:
                return CommandPart(
                    kind=self.kind,
                    utterance=f"{writer.say_verb(verb=Verb.GO)} to the "
                    f"{writer.location_phrases[location.identifier]} then",
                    steps=(NavigateToLocationStep(location_name=location.identifier),),
                    referenced_entity_identifiers=frozenset({location.identifier}),
                    focus=LocationFocus(location=location.identifier),
                )
        return None


@dataclass(kw_only=True)
class ChangeContainerTemplate(CommandTemplate[NoFocus, NoFocus]):
    """
    Open furniture that is closed, or close furniture that stands open.
    """

    opens: bool
    """
    Whether the template opens rather than closes.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        place = writer.choose(
            options=[
                place
                for place in writer.spoken_furniture
                if place.identifier in writer.context.scene.openable_place_identifiers
                and writer.is_closed(location=place.identifier) == self.opens
            ]
        )
        if place is None:
            return None
        step = (
            OpenStep(location_name=place.identifier)
            if self.opens
            else CloseStep(location_name=place.identifier)
        )
        return CommandPart(
            kind=self.kind,
            utterance=f"{step.action_name} the "
            f"{writer.location_phrases[place.identifier]}",
            steps=(NavigateToLocationStep(location_name=place.identifier), step),
            referenced_entity_identifiers=frozenset({place.identifier}),
            focus=NoFocus(),
        )


# %% objects
@dataclass(kw_only=True)
class TakeObjectFromPlacementTemplate(CommandTemplate[NoFocus, HeldObjectFocus]):
    """
    Take an object from a piece of furniture, then do something with it.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        fetch = writer.choose_fetch(with_label=True, with_category=True)
        if fetch is None:
            return None
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.TAKE)} "
            f"{writer.write_indefinite_noun_phrase(label=fetch.phrase)} from the "
            f"{writer.location_phrases[fetch.mention.location]} and",
            steps=fetch.steps,
            referenced_entity_identifiers=fetch.mention.identifiers,
            focus=HeldObjectFocus(mention=fetch.mention),
        )


@dataclass(kw_only=True)
class BringMeObjectFromPlacementTemplate(CommandTemplate[NoFocus, NoFocus]):
    """
    Bring the operator an object from a piece of furniture.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        fetch = writer.choose_fetch(with_label=True, with_category=False)
        if fetch is None:
            return None
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.BRING)} me "
            f"{writer.write_indefinite_noun_phrase(label=fetch.phrase)} from the "
            f"{writer.location_phrases[fetch.mention.location]}",
            steps=(
                *fetch.steps,
                *DeliverObjectToMeTemplate.deliver_steps(mention=fetch.mention),
            ),
            referenced_entity_identifiers=fetch.mention.identifiers
            | {PersonName.OPERATOR},
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class FindObjectInRoomTemplate(CommandTemplate[NoFocus, ObjectFocus]):
    """
    Find an object in a room, then do something with it.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        mention = writer.choose(
            options=[
                mention
                for room in writer.spoken_rooms
                if (mention := writer.choose_object_to_find(location=room.identifier))
                is not None
            ]
        )
        if mention is None:
            return None
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.FIND)} "
            f"{writer.write_indefinite_noun_phrase(label=mention.argument)} in the "
            f"{writer.location_phrases[mention.location]} then",
            steps=(
                NavigateToLocationStep(location_name=mention.location),
                FindObjectStep(object_name=mention.argument),
            ),
            referenced_entity_identifiers=mention.identifiers,
            focus=ObjectFocus(mention=mention),
        )


@dataclass(kw_only=True)
class FindObjectTemplate(CommandTemplate[LocationFocus, ObjectFocus]):
    """
    Follow-up: find an object where the robot is.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: LocationFocus
    ) -> CommandPart | None:
        mention = writer.choose_object_to_find(location=focus.location)
        if mention is None:
            return None
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.FIND)} "
            f"{writer.write_indefinite_noun_phrase(label=mention.argument)} and",
            steps=(FindObjectStep(object_name=mention.argument),),
            referenced_entity_identifiers=mention.identifiers,
            focus=ObjectFocus(mention=mention),
        )


@dataclass(kw_only=True)
class TakeObjectTemplate(CommandTemplate[ObjectFocus, HeldObjectFocus]):
    """
    Follow-up: take the found object, then do something with it.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: ObjectFocus
    ) -> CommandPart | None:
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.TAKE)} it and",
            steps=(PickUpStep(object_name=focus.mention.argument),),
            focus=HeldObjectFocus(mention=focus.mention),
        )


@dataclass(kw_only=True)
class PlaceObjectTemplate(CommandTemplate[HeldObjectFocus, NoFocus]):
    """
    Follow-up: put the held object on other furniture, or in the only trash can.
    """

    into_trash: bool
    """
    Whether the object goes into the trash rather than on furniture the command names.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: HeldObjectFocus
    ) -> CommandPart | None:
        if self.into_trash:
            place = writer.trash_cans[0] if len(writer.trash_cans) == 1 else None
        else:
            place = writer.choose(
                options=[
                    place
                    for place in writer.placement_furniture
                    if place.identifier != focus.mention.location
                ]
            )
        if place is None:
            return None
        utterance = (
            "throw it in the trash"
            if self.into_trash
            else f"{writer.say_verb(verb=Verb.PLACE)} it "
            f"{writer.describe_surface(place=place.identifier)}"
        )
        return CommandPart(
            kind=self.kind,
            utterance=utterance,
            steps=(
                NavigateToLocationStep(location_name=place.identifier),
                PlaceStep(
                    object_name=focus.mention.argument, location_name=place.identifier
                ),
            ),
            referenced_entity_identifiers=frozenset({place.identifier}),
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class DeliverObjectToMeTemplate(CommandTemplate[HeldObjectFocus, NoFocus]):
    """
    Follow-up: give the held object to the operator.
    """

    @staticmethod
    def deliver_steps(*, mention: ObjectMention) -> tuple[PlanStep, ...]:
        """
        :param mention: The held object.
        :return: Going back to the operator and handing it over.
        """
        return (
            NavigateToPersonStep(person_name=PersonName.OPERATOR),
            GiveStep(object_name=mention.argument, person_name=PersonName.OPERATOR),
        )

    def write_part(
        self, *, writer: CommandWriter, focus: HeldObjectFocus
    ) -> CommandPart | None:
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.DELIVER)} it to me",
            steps=self.deliver_steps(mention=focus.mention),
            referenced_entity_identifiers=frozenset({PersonName.OPERATOR}),
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class DeliverObjectToPersonInRoomTemplate(CommandTemplate[HeldObjectFocus, NoFocus]):
    """
    Follow-up: give the held object to a person in a room.
    """

    reference: PersonReference
    """
    How the command names the person.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: HeldObjectFocus
    ) -> CommandPart | None:
        mention = writer.choose(
            options=writer.mention_guests(
                locations=writer.spoken_rooms, reference=self.reference
            )
        )
        if mention is None:
            return None
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.DELIVER)} it to "
            f"{mention.speak(article=Article.THE)} "
            f"{writer.describe_whereabouts(location=mention.location)}",
            steps=(
                *mention.find_steps(),
                GiveStep(
                    object_name=focus.mention.argument, person_name=mention.argument
                ),
            ),
            referenced_entity_identifiers=mention.identifiers,
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class CountObjectsOnPlacementTemplate(CommandTemplate[NoFocus, NoFocus]):
    """
    Tell the operator how many objects of a category lie on a piece of furniture.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        categories_by_place = {
            place.identifier: categories
            for place in writer.spoken_furniture
            if (
                categories := [
                    ensure_plural(category)
                    for category in writer.object_words(
                        location=place.identifier,
                        state=writer.opened_truth(location=place.identifier),
                        with_label=False,
                        with_category=True,
                    )
                    if not NounCountability().is_uncountable(noun=category)
                ]
            )
        }
        place = writer.choose(options=list(categories_by_place))
        if place is None:
            return None
        plural_category = writer.random_number_generator.choice(
            categories_by_place[place]
        )
        access = writer.access_container(location=place)
        return CommandPart(
            kind=self.kind,
            utterance=f"tell me how many {plural_category} there are "
            f"{writer.describe_surface(place=place)}",
            steps=(
                NavigateToLocationStep(location_name=place),
                *access.opening,
                CountObjectsStep(object_name=plural_category),
                *access.closing,
                *self.report_steps(),
            ),
            referenced_entity_identifiers=frozenset({place, PersonName.OPERATOR}),
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class TellObjectPropertyOnPlacementTemplate(CommandTemplate[NoFocus, NoFocus]):
    """
    Tell the operator which object on a piece of furniture is the biggest or alike,
    among all objects or among one category.
    """

    by_category: bool
    """
    Whether the operator asks among one category rather than among all objects.
    """

    def object_phrases(self, *, writer: CommandWriter, place: str) -> list[str]:
        """
        :param writer: Knows the objects.
        :param place: A piece of furniture.
        :return: The words the operator may ask among for the objects on it.
        """
        words = writer.object_words(
            location=place,
            state=writer.opened_truth(location=place),
            with_label=not self.by_category,
            with_category=self.by_category,
        )
        if self.by_category or not words:
            return words
        return [DescriptorObjectWord.OBJECT]

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        phrases_by_place = {
            place.identifier: phrases
            for place in writer.spoken_furniture
            if (phrases := self.object_phrases(writer=writer, place=place.identifier))
        }
        place = writer.choose(options=list(phrases_by_place))
        if place is None:
            return None
        phrase = writer.random_number_generator.choice(phrases_by_place[place])
        superlative = writer.random_number_generator.choice(list(ObjectSuperlative))
        access = writer.access_container(location=place)
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.TELL)} me what is the "
            f"{superlative} {phrase} {writer.describe_surface(place=place)}",
            steps=(
                NavigateToLocationStep(location_name=place),
                *access.opening,
                FindObjectStep(object_name=phrase, superlative=superlative),
                *access.closing,
                *self.report_steps(),
            ),
            referenced_entity_identifiers=frozenset(
                {
                    place,
                    PersonName.OPERATOR,
                    *(
                        match.identifier
                        for match in writer.match_objects(
                            phrase=phrase,
                            location=place,
                            state=writer.opened_truth(location=place),
                        )
                    ),
                }
            ),
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class CarryObjectFromRoomTemplate(CommandTemplate[NoFocus, NoFocus]):
    """
    Take an object from one room and carry it to another.
    """

    any_object: bool
    """
    Whether the operator asks for anything rather than naming the object.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        fetch = writer.choose(
            options=[
                fetch
                for room in writer.spoken_rooms
                for fetch in (
                    [
                        writer.write_fetch(
                            location=room, phrase=DescriptorObjectWord.SOMETHING
                        )
                    ]
                    if self.any_object
                    else writer.fetch_options(
                        locations=(room,), with_label=True, with_category=False
                    )
                )
                if fetch is not None
            ]
        )
        if fetch is None:
            return None
        source = writer.location_rooms[fetch.mention.location]
        destination = writer.choose(
            options=[room for room in writer.spoken_rooms if room.identifier != source]
        )
        if destination is None:
            return None
        thing = (
            fetch.phrase
            if self.any_object
            else writer.write_indefinite_noun_phrase(label=fetch.phrase)
        )
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.TAKE)} {thing} from the "
            f"{writer.location_phrases[source]} and "
            f"{writer.say_verb(verb=Verb.CARRY)} it to the "
            f"{writer.location_phrases[destination.identifier]}",
            steps=(
                *fetch.steps,
                NavigateToLocationStep(location_name=destination.identifier),
            ),
            referenced_entity_identifiers=fetch.mention.identifiers
            | {source, destination.identifier},
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class RepeatWithOtherObjectTemplate(CommandTemplate[NoFocus, NoFocus]):
    """
    Take an object from a piece of furniture and put it on another, then do the same
    with an object from a third piece of furniture.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        first = writer.choose_fetch(with_label=True, with_category=True)
        if first is None:
            return None
        destination = writer.choose(
            options=[
                place
                for place in writer.placement_furniture
                if place.identifier != first.mention.location
            ]
        )
        if destination is None:
            return None
        second = writer.choose(
            options=[
                fetch
                for fetch in writer.fetch_options(
                    locations=writer.spoken_furniture,
                    with_label=True,
                    with_category=True,
                )
                if fetch.mention.location
                not in (first.mention.location, destination.identifier)
                and fetch.mention.object_identifiers.isdisjoint(
                    first.mention.object_identifiers
                )
            ]
        )
        if second is None:
            return None
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.TAKE)} "
            f"{writer.write_indefinite_noun_phrase(label=first.phrase)} from the "
            f"{writer.location_phrases[first.mention.location]} and "
            f"{writer.say_verb(verb=Verb.PLACE)} it "
            f"{writer.describe_surface(place=destination.identifier)}, then do the same "
            f"with {writer.write_indefinite_noun_phrase(label=second.phrase)} from the "
            f"{writer.location_phrases[second.mention.location]}",
            steps=self.deliver_steps(fetch=first, destination=destination),
            next_command_steps=self.deliver_steps(
                fetch=second, destination=destination
            ),
            referenced_entity_identifiers=first.mention.identifiers
            | second.mention.identifiers
            | {destination.identifier},
            focus=NoFocus(),
        )

    @staticmethod
    def deliver_steps(
        *, fetch: FetchedObject, destination: ScenePlace
    ) -> tuple[PlanStep, ...]:
        """
        :param fetch: How to take an object.
        :param destination: The furniture it goes on.
        :return: Taking the object and putting it on the furniture.
        """
        return (
            *fetch.steps,
            NavigateToLocationStep(location_name=destination.identifier),
            PlaceStep(
                object_name=fetch.mention.argument,
                location_name=destination.identifier,
            ),
        )


# %% people
@dataclass(kw_only=True)
class FindPersonInRoomTemplate(CommandTemplate[NoFocus, PersonFocus]):
    """
    Find, meet or greet a person in a room, then do something with them.
    """

    verb: Verb
    """
    What the robot is asked to do with the person.
    """

    reference: PersonReference
    """
    How the command names the person.
    """

    article: Article
    """
    The article before a description of the person.
    """

    greets: bool
    """
    Whether the robot greets the person once found.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        mention = writer.choose(
            options=writer.mention_guests(
                locations=writer.spoken_rooms, reference=self.reference
            )
        )
        if mention is None:
            return None
        greeting = (SayStep(text=SayToken.GREETING),) if self.greets else ()
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=self.verb)} "
            f"{mention.speak(article=self.article)} "
            f"{writer.describe_whereabouts(location=mention.location)} and",
            steps=(*mention.find_steps(), *greeting),
            referenced_entity_identifiers=mention.identifiers,
            focus=PersonFocus(mention=mention),
        )


@dataclass(kw_only=True)
class FindPersonTemplate(CommandTemplate[LocationFocus, PersonFocus]):
    """
    Follow-up: find or meet a person where the robot is.
    """

    verb: Verb
    """
    What the robot is asked to do with the person.
    """

    reference: PersonReference
    """
    How the command names the person.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: LocationFocus
    ) -> CommandPart | None:
        mention = writer.choose(
            options=writer.mention_guests(
                locations=[
                    location
                    for location in writer.spoken_locations
                    if location.identifier == focus.location
                ],
                reference=self.reference,
            )
        )
        if mention is None:
            return None
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=self.verb)} "
            f"{mention.speak(article=Article.THE)} and",
            steps=(FindPersonStep(person_descriptor=mention.argument),),
            referenced_entity_identifiers=frozenset({mention.person.name}),
            focus=PersonFocus(mention=mention),
        )


@dataclass(kw_only=True)
class TellFactTemplate(CommandTemplate[PersonFocus, NoFocus]):
    """
    Follow-up: tell the found person a fact.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: PersonFocus
    ) -> CommandPart | None:
        fact = writer.random_number_generator.choice(sorted(writer.facts))
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.TALK)} {fact}",
            steps=(SayStep(text=writer.facts[fact]),),
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class TalkToGesturingPersonInRoomTemplate(CommandTemplate[NoFocus, NoFocus]):
    """
    Tell a fact to a person described by gesture in a room.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        mention = writer.choose(
            options=writer.mention_guests(
                locations=writer.spoken_rooms, reference=PersonReference.GESTURE
            )
        )
        if mention is None:
            return None
        fact = writer.random_number_generator.choice(sorted(writer.facts))
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.TALK)} {fact} to "
            f"{mention.speak(article=Article.THE)} "
            f"{writer.describe_whereabouts(location=mention.location)}",
            steps=(*mention.find_steps(), SayStep(text=writer.facts[fact])),
            referenced_entity_identifiers=mention.identifiers,
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class AskPersonInRoomTemplate(CommandTemplate[NoFocus, NoFocus]):
    """
    Ask a person described by gesture or posture in a room a question.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        mention = writer.choose(
            options=writer.mention_guests(
                locations=writer.spoken_rooms,
                reference=PersonReference.GESTURE_OR_POSTURE,
            )
        )
        if mention is None:
            return None
        question = writer.random_number_generator.choice(sorted(writer.questions))
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.ASK)} "
            f"{mention.speak(article=Article.THE)} "
            f"{writer.describe_whereabouts(location=mention.location)} {question}",
            steps=(*mention.find_steps(), SayStep(text=writer.questions[question])),
            referenced_entity_identifiers=mention.identifiers,
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class EscortPersonTemplate(CommandTemplate[PersonFocus, NoFocus]):
    """
    Follow-up: follow the found person, or follow or guide them to a location.
    """

    escort: Escort
    """
    How the robot escorts the person.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: PersonFocus
    ) -> CommandPart | None:
        destination = None
        if self.escort.has_destination:
            destination = writer.choose(
                options=writer.escort_destinations(
                    location=focus.mention.person.location
                )
            )
            if destination is None:
                return None
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=self.escort.verb)} them"
            + writer.describe_destination(destination=destination),
            steps=(
                self.escort.write_step(
                    person_argument=focus.mention.argument, destination=destination
                ),
            ),
            referenced_entity_identifiers=writer.destination_identifiers(
                destination=destination
            ),
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class EscortFromLocationTemplate(CommandTemplate[NoFocus, NoFocus]):
    """
    Follow or guide a person from where they are. A person escorted to a destination
    waits at furniture, else anywhere.
    """

    reference: PersonReference
    """
    How the command names the person.
    """

    escort: Escort
    """
    How the robot escorts the person.
    """

    to_room: bool = False
    """
    Whether the escort ends in a room rather than at any location.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        mention = writer.choose(
            options=writer.mention_guests(
                locations=(
                    writer.spoken_furniture
                    if self.escort.has_destination
                    else writer.spoken_locations
                ),
                reference=self.reference,
            )
        )
        if mention is None:
            return None
        destination = None
        if self.escort.has_destination:
            destination = writer.choose(
                options=[
                    destination
                    for destination in writer.escort_destinations(
                        location=mention.location
                    )
                    if not self.to_room or isinstance(destination, SceneRoom)
                ]
            )
            if destination is None:
                return None
        person = mention.speak(article=Article.THE)
        origin = (
            f"from the {writer.location_phrases[mention.location]}"
            if destination
            else writer.describe_whereabouts(location=mention.location)
        )
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=self.escort.verb)} {person} {origin}"
            + writer.describe_destination(destination=destination),
            steps=(
                *mention.find_steps(),
                self.escort.write_step(
                    person_argument=mention.argument, destination=destination
                ),
            ),
            referenced_entity_identifiers=mention.identifiers
            | writer.destination_identifiers(destination=destination),
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class MeetPersonThenFindInRoomTemplate(CommandTemplate[NoFocus, NoFocus]):
    """
    Meet a person by name at furniture, then find them in the room they walk to.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        mention = writer.choose(
            options=[
                mention
                for mention in writer.mention_guests(
                    locations=writer.spoken_furniture,
                    reference=PersonReference.NAME,
                    walking=True,
                )
                if mention.person.location_after_meeting in writer.location_phrases
            ]
        )
        if mention is None or (room := mention.person.location_after_meeting) is None:
            return None
        return CommandPart(
            kind=self.kind,
            utterance=f"{writer.say_verb(verb=Verb.MEET)} {mention.argument} at the "
            f"{writer.location_phrases[mention.location]} then "
            f"{writer.say_verb(verb=Verb.FIND)} them in the "
            f"{writer.location_phrases[room]}",
            steps=(
                *mention.find_steps(),
                NavigateToLocationStep(location_name=room),
                FindPersonStep(person_descriptor=mention.argument),
            ),
            referenced_entity_identifiers=mention.identifiers | {room},
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class CountPeopleInRoomTemplate(CommandTemplate[NoFocus, NoFocus]):
    """
    Tell the operator how many people of a gesture, a posture or a clothing are in a
    room.
    """

    by_clothing: bool
    """
    Whether the people are counted by clothing rather than by gesture or posture.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        room = writer.choose(options=writer.spoken_rooms)
        if room is None:
            return None
        room_phrase = writer.location_phrases[room.identifier]
        random_number_generator = writer.random_number_generator
        if self.by_clothing:
            color = random_number_generator.choice(list(Color))
            item = random_number_generator.choice(list(ClothingItem))
            descriptor = PersonState.describe_clothing(color=color, item=item).plural
            utterance = (
                f"tell me how many people in the {room_phrase} are wearing "
                f"{color} {ensure_plural(item)}"
            )
        else:
            descriptor = random_number_generator.choice(
                [
                    description.plural
                    for description in (
                        *PersonState.gesture_descriptions.values(),
                        *PersonState.posture_descriptions.values(),
                    )
                ]
            )
            utterance = f"tell me how many {descriptor} are in the {room_phrase}"
        return CommandPart(
            kind=self.kind,
            utterance=utterance,
            steps=(
                NavigateToLocationStep(location_name=room.identifier),
                CountPeopleStep(person_descriptor=descriptor),
                *self.report_steps(),
            ),
            referenced_entity_identifiers=frozenset(
                {room.identifier, PersonName.OPERATOR}
            ),
            focus=NoFocus(),
        )


@dataclass(kw_only=True)
class TellPersonInformationTemplate(CommandTemplate[NoFocus, NoFocus]):
    """
    Tell the name, pose or gesture of the only person at a location, to the operator or
    to the only person at other furniture.
    """

    to_person: bool
    """
    Whether the robot tells another person rather than the operator.
    """

    def write_part(
        self, *, writer: CommandWriter, focus: NoFocus
    ) -> CommandPart | None:
        lone_guests = writer.mention_guests(
            locations=(
                writer.spoken_furniture if self.to_person else writer.spoken_locations
            ),
            reference=PersonReference.ANYONE,
        )
        mention = writer.choose(options=lone_guests)
        if mention is None:
            return None
        listener = None
        if self.to_person:
            listener = writer.choose(
                options=[
                    other for other in lone_guests if other.location != mention.location
                ]
            )
            if listener is None:
                return None
        feature = writer.random_number_generator.choice(
            [
                feature
                for feature in (
                    PersonFeature.NAME,
                    PersonFeature.POSE,
                    PersonFeature.GESTURE,
                )
                if mention.person.describe_feature(feature=feature) is not None
            ]
        )
        whereabouts = writer.describe_whereabouts(location=mention.location)
        if listener is None:
            utterance = (
                f"{writer.say_verb(verb=Verb.TELL)} me the {feature} of the person "
                f"{whereabouts}"
            )
            telling = self.report_steps()
            listener_identifiers = frozenset({PersonName.OPERATOR})
        else:
            utterance = (
                f"{writer.say_verb(verb=Verb.TELL)} the {feature} of the person "
                f"{whereabouts} to the person "
                f"{writer.describe_whereabouts(location=listener.location)}"
            )
            telling = (*listener.find_steps(), SayStep(text=SayToken.RESULT))
            listener_identifiers = listener.identifiers
        return CommandPart(
            kind=self.kind,
            utterance=utterance,
            steps=(
                *mention.find_steps(),
                FindOutStep(person_name=mention.argument, feature=feature),
                *telling,
            ),
            referenced_entity_identifiers=mention.identifiers | listener_identifiers,
            focus=NoFocus(),
        )


# %% registry
class CommandTemplateRegistry:
    """
    Every command template, and the grammar that chains them.
    """

    @classproperty
    @memoize
    def templates(cls) -> dict[CommandKind, CommandTemplate]:
        """
        The template of each command kind.
        """
        templates = (
            GoToLocationTemplate(kind=CommandKind.GO_TO_LOCATION),
            TakeObjectFromPlacementTemplate(
                kind=CommandKind.TAKE_OBJECT_FROM_PLACEMENT
            ),
            FindPersonInRoomTemplate(
                kind=CommandKind.FIND_PERSON_IN_ROOM,
                verb=Verb.FIND,
                reference=PersonReference.GESTURE_OR_POSTURE,
                article=Article.A,
                greets=False,
            ),
            FindObjectInRoomTemplate(kind=CommandKind.FIND_OBJECT_IN_ROOM),
            FindPersonInRoomTemplate(
                kind=CommandKind.MEET_PERSON_IN_ROOM,
                verb=Verb.MEET,
                reference=PersonReference.NAME,
                article=Article.THE,
                greets=False,
            ),
            CountObjectsOnPlacementTemplate(
                kind=CommandKind.COUNT_OBJECTS_ON_PLACEMENT
            ),
            CountPeopleInRoomTemplate(
                kind=CommandKind.COUNT_PEOPLE_IN_ROOM, by_clothing=False
            ),
            TellPersonInformationTemplate(
                kind=CommandKind.TELL_PERSON_INFORMATION_AT_LOCATION, to_person=False
            ),
            TellObjectPropertyOnPlacementTemplate(
                kind=CommandKind.TELL_OBJECT_PROPERTY_ON_PLACEMENT, by_category=False
            ),
            TalkToGesturingPersonInRoomTemplate(
                kind=CommandKind.TALK_TO_GESTURING_PERSON_IN_ROOM
            ),
            EscortFromLocationTemplate(
                kind=CommandKind.FOLLOW_NAMED_PERSON_FROM_LOCATION_TO_ROOM,
                reference=PersonReference.NAME,
                escort=Escort.FOLLOW_TO,
                to_room=True,
            ),
            EscortFromLocationTemplate(
                kind=CommandKind.GUIDE_NAMED_PERSON_FROM_LOCATION,
                reference=PersonReference.NAME,
                escort=Escort.GUIDE_TO,
            ),
            EscortFromLocationTemplate(
                kind=CommandKind.GUIDE_DESCRIBED_PERSON_FROM_LOCATION,
                reference=PersonReference.GESTURE_OR_POSTURE,
                escort=Escort.GUIDE_TO,
            ),
            EscortFromLocationTemplate(
                kind=CommandKind.GUIDE_PERSON_BY_CLOTHING_FROM_LOCATION,
                reference=PersonReference.CLOTHING,
                escort=Escort.GUIDE_TO,
            ),
            BringMeObjectFromPlacementTemplate(
                kind=CommandKind.BRING_ME_OBJECT_FROM_PLACEMENT
            ),
            TellObjectPropertyOnPlacementTemplate(
                kind=CommandKind.TELL_CATEGORY_PROPERTY_ON_PLACEMENT, by_category=True
            ),
            FindPersonInRoomTemplate(
                kind=CommandKind.GREET_PERSON_BY_CLOTHING_IN_ROOM,
                verb=Verb.GREET,
                reference=PersonReference.CLOTHING,
                article=Article.THE,
                greets=True,
            ),
            FindPersonInRoomTemplate(
                kind=CommandKind.GREET_NAMED_PERSON_IN_ROOM,
                verb=Verb.GREET,
                reference=PersonReference.NAME,
                article=Article.THE,
                greets=True,
            ),
            MeetPersonThenFindInRoomTemplate(
                kind=CommandKind.MEET_PERSON_AT_LOCATION_THEN_FIND_IN_ROOM
            ),
            CountPeopleInRoomTemplate(
                kind=CommandKind.COUNT_PEOPLE_BY_CLOTHING_IN_ROOM, by_clothing=True
            ),
            TellPersonInformationTemplate(
                kind=CommandKind.TELL_PERSON_INFORMATION_TO_PERSON, to_person=True
            ),
            EscortFromLocationTemplate(
                kind=CommandKind.FOLLOW_DESCRIBED_PERSON_AT_LOCATION,
                reference=PersonReference.GESTURE_OR_POSTURE,
                escort=Escort.FOLLOW,
            ),
            FindObjectTemplate(kind=CommandKind.FIND_OBJECT),
            FindPersonTemplate(
                kind=CommandKind.FIND_DESCRIBED_PERSON,
                verb=Verb.FIND,
                reference=PersonReference.GESTURE_OR_POSTURE,
            ),
            FindPersonTemplate(
                kind=CommandKind.MEET_NAMED_PERSON,
                verb=Verb.MEET,
                reference=PersonReference.NAME,
            ),
            PlaceObjectTemplate(
                kind=CommandKind.PLACE_OBJECT_ON_PLACEMENT, into_trash=False
            ),
            PlaceObjectTemplate(kind=CommandKind.PUT_OBJECT_IN_TRASH, into_trash=True),
            DeliverObjectToMeTemplate(kind=CommandKind.DELIVER_OBJECT_TO_ME),
            DeliverObjectToPersonInRoomTemplate(
                kind=CommandKind.DELIVER_OBJECT_TO_DESCRIBED_PERSON_IN_ROOM,
                reference=PersonReference.GESTURE_OR_POSTURE,
            ),
            DeliverObjectToPersonInRoomTemplate(
                kind=CommandKind.DELIVER_OBJECT_TO_NAMED_PERSON_IN_ROOM,
                reference=PersonReference.NAME,
            ),
            TellFactTemplate(kind=CommandKind.TELL_FACT),
            EscortPersonTemplate(kind=CommandKind.FOLLOW_PERSON, escort=Escort.FOLLOW),
            EscortPersonTemplate(
                kind=CommandKind.FOLLOW_PERSON_TO_LOCATION,
                escort=Escort.FOLLOW_TO,
            ),
            EscortPersonTemplate(
                kind=CommandKind.GUIDE_PERSON_TO_LOCATION,
                escort=Escort.GUIDE_TO,
            ),
            TakeObjectTemplate(kind=CommandKind.TAKE_OBJECT),
            ChangeContainerTemplate(kind=CommandKind.OPEN_LOCATION, opens=True),
            ChangeContainerTemplate(kind=CommandKind.CLOSE_LOCATION, opens=False),
            CarryObjectFromRoomTemplate(
                kind=CommandKind.CARRY_OBJECT_FROM_ROOM_TO_ROOM, any_object=False
            ),
            CarryObjectFromRoomTemplate(
                kind=CommandKind.CARRY_SOMETHING_FROM_ROOM_TO_ROOM, any_object=True
            ),
            AskPersonInRoomTemplate(kind=CommandKind.ASK_PERSON_IN_ROOM),
            RepeatWithOtherObjectTemplate(kind=CommandKind.REPEAT_WITH_OTHER_OBJECT),
        )
        return {template.kind: template for template in templates}

    @classmethod
    def templates_needing(
        cls, *, focus_type: type[Focus], writer: CommandWriter
    ) -> list[CommandTemplate]:
        """
        :param focus_type: What a part of a command leaves to the next.
        :param writer: Knows which command kinds were written least.
        :return: The templates that act on it, the rarest kinds first, which are the
            main templates for :class:`NoFocus`.
        """
        return [
            cls.templates[kind]
            for kind in writer.kind_balance.order_rarest_first(
                options=[
                    template.kind
                    for template in cls.templates.values()
                    if template.needed_focus_type is focus_type
                ],
                random_number_generator=writer.random_number_generator,
            )
        ]
