"""
What is true in a map and what the robot knows of it: where the robot, the people and the
objects are, and which containers are open.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property
from random import Random

from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Apple,
    Bottle,
    Bowl,
    Cup,
    Mug,
    Plate,
    Spoon,
)

from cramspeech.plan_dataset.plan_language import PersonFeature, PersonName
from cramspeech.plan_dataset.scene import (
    EntityNamer,
    GeneralPurposeServiceRobotScene,
    SceneObject,
    SceneReader,
)


# %% vocabulary
class PersonPosture(StrEnum):
    """
    Posture labels aligned with RoboKudo GPSR human analysis.
    """

    SITTING = "sitting"
    """
    The person is seated.
    """

    STANDING = "standing"
    """
    The person is standing upright.
    """

    LAYING = "laying"
    """
    The person is lying down.
    """


class PersonGesture(StrEnum):
    """
    Gesture labels aligned with RoboKudo GPSR human analysis.
    """

    NONE = "No gesture"
    """
    The person is not performing a gesture.
    """

    WAVING = "waving"
    """
    The person is waving.
    """

    RAISING_LEFT_ARM = "raising left arm"
    """
    The person is raising their left arm.
    """

    RAISING_RIGHT_ARM = "raising right arm"
    """
    The person is raising their right arm.
    """

    POINTING_LEFT = "pointing left"
    """
    The person is pointing to the left.
    """

    POINTING_RIGHT = "pointing right"
    """
    The person is pointing to the right.
    """


class Color(StrEnum):
    """
    Clothing and object color labels aligned with RoboKudo and RoboCup@Home.
    """

    BLUE = "blue"
    """
    Blue color.
    """

    YELLOW = "yellow"
    """
    Yellow color.
    """

    BLACK = "black"
    """
    Black color.
    """

    WHITE = "white"
    """
    White color.
    """

    RED = "red"
    """
    Red color.
    """

    ORANGE = "orange"
    """
    Orange color.
    """

    GRAY = "gray"
    """
    Gray color.
    """


class ClothingItem(StrEnum):
    """
    Clothing garment labels aligned with RoboKudo and RoboCup@Home.
    """

    T_SHIRT = "t shirt"
    """
    A short-sleeved T-shirt.
    """

    SHIRT = "shirt"
    """
    A collared or button-up shirt.
    """

    BLOUSE = "blouse"
    """
    A blouse.
    """

    SWEATER = "sweater"
    """
    A knitted sweater or pullover.
    """

    COAT = "coat"
    """
    An overcoat.
    """

    JACKET = "jacket"
    """
    A jacket.
    """


class DescriptorPersonWord(StrEnum):
    """
    Generic person nouns recognized inside spoken person descriptors.
    """

    PERSON = "person"
    """
    Singular person noun.
    """

    PERSONS = "persons"
    """
    Plural persons noun used by official templates.
    """

    PEOPLE = "people"
    """
    Plural people noun.
    """

    SOMEONE = "someone"
    """
    Indefinite person pronoun.
    """

    ANYONE = "anyone"
    """
    Unrestricted person pronoun.
    """


class DescriptorObjectWord(StrEnum):
    """
    Generic object nouns recognized in spoken object queries and count phrases.
    """

    OBJECT = "object"
    """
    Singular generic object noun.
    """

    OBJECTS = "objects"
    """
    Plural generic object noun.
    """

    ITEM = "item"
    """
    Singular generic item noun.
    """

    ITEMS = "items"
    """
    Plural generic item noun.
    """

    THING = "thing"
    """
    Singular informal object noun.
    """

    THINGS = "things"
    """
    Plural informal object noun.
    """


class DescriptorConnector(StrEnum):
    """
    Grammatical words ignored when parsing spoken person descriptors.
    """

    THE = "the"
    """
    Definite article.
    """

    A = "a"
    """
    Indefinite article before consonant sounds.
    """

    AN = "an"
    """
    Indefinite article before vowel sounds.
    """

    IN = "in"
    """
    Preposition introducing clothing.
    """

    WEARING = "wearing"
    """
    Participle introducing clothing.
    """

    WITH = "with"
    """
    Preposition introducing an attribute.
    """

    WHO = "who"
    """
    Relative pronoun.
    """

    IS = "is"
    """
    Singular copula verb.
    """

    ARE = "are"
    """
    Plural copula verb.
    """

    DRESSED = "dressed"
    """
    Participle introducing clothing.
    """


class DescriptorSynonym(StrEnum):
    """
    Alternative spellings mapped to canonical posture or color attributes.
    """

    LYING = "lying"
    """
    Standard English spelling of laying posture.
    """

    GREY = "grey"
    """
    British spelling of gray color.
    """


# %% states
@dataclass(frozen=True, kw_only=True)
class PersonDescriptorConstraint:
    """
    Structured person attributes parsed from a spoken descriptor.
    """

    posture: PersonPosture | None = None
    """
    Required posture when constrained.
    """

    gesture: PersonGesture | None = None
    """
    Required gesture when constrained.
    """

    clothing_color: Color | None = None
    """
    Required clothing color when constrained.
    """

    clothing_item: ClothingItem | None = None
    """
    Required clothing item when constrained.
    """

    @property
    def is_unconstrained(self) -> bool:
        """
        Whether the descriptor specifies no posture, gesture, or clothing attribute.
        """
        return not any(
            (self.posture, self.gesture, self.clothing_color, self.clothing_item)
        )

    def combine(
        self, *, other: PersonDescriptorConstraint
    ) -> PersonDescriptorConstraint | None:
        """
        :param other: Another attribute constraint from the same descriptor phrase.
        :return: The merged constraint, or none if both constrain an attribute
            differently.
        """
        if any(
            mine is not None and theirs is not None and mine != theirs
            for mine, theirs in (
                (self.posture, other.posture),
                (self.gesture, other.gesture),
                (self.clothing_color, other.clothing_color),
                (self.clothing_item, other.clothing_item),
            )
        ):
            return None
        return PersonDescriptorConstraint(
            posture=other.posture or self.posture,
            gesture=other.gesture or self.gesture,
            clothing_color=other.clothing_color or self.clothing_color,
            clothing_item=other.clothing_item or self.clothing_item,
        )

    def satisfied_by(self, *, person: PersonState) -> bool:
        """
        :param person: A person state in the environment.
        :return: Whether every constrained attribute matches the person.
        """
        return all(
            required is None or actual == required
            for required, actual in (
                (self.posture, person.posture),
                (self.gesture, person.gesture),
                (self.clothing_color, person.clothing_color),
                (self.clothing_item, person.clothing_item),
            )
        )


@dataclass(frozen=True, kw_only=True)
class PersonState:
    """
    Where a person is and how perception describes them.
    """

    name: str
    """
    How plans call the person.
    """

    location: str
    """
    The identifier of the room or place the person is at.
    """

    posture: PersonPosture | None = None
    """
    The person's posture when observed.
    """

    gesture: PersonGesture = PersonGesture.NONE
    """
    The person's gesture.
    """

    clothing_color: Color | None = None
    """
    The color of the person's clothing when observed.
    """

    clothing_item: ClothingItem | None = None
    """
    The type of garment the person wears when observed.
    """

    location_after_meeting: str | None = None
    """
    The room the person walks to once the robot found them, or none if they stay.
    """

    @classproperty
    @memoize
    def gesture_phrases(cls) -> dict[tuple[str, ...], PersonGesture]:
        """
        Spoken RoboKudo and CommandGenerator gesture word tuples mapped to
        :class:`PersonGesture`.
        """
        return {
            (PersonGesture.WAVING.value,): PersonGesture.WAVING,
            ("raising", "left", "arm"): PersonGesture.RAISING_LEFT_ARM,
            ("raising", "their", "left", "arm"): PersonGesture.RAISING_LEFT_ARM,
            ("raising", "right", "arm"): PersonGesture.RAISING_RIGHT_ARM,
            ("raising", "their", "right", "arm"): PersonGesture.RAISING_RIGHT_ARM,
            ("pointing", "left"): PersonGesture.POINTING_LEFT,
            ("pointing", "to", "the", "left"): PersonGesture.POINTING_LEFT,
            ("pointing", "right"): PersonGesture.POINTING_RIGHT,
            ("pointing", "to", "the", "right"): PersonGesture.POINTING_RIGHT,
        }

    @classproperty
    @memoize
    def phrase_constraints(
        cls,
    ) -> dict[tuple[str, ...], PersonDescriptorConstraint]:
        """
        Word-tuple table mapping posture, gesture, color, and clothing phrases to
        constraints.
        """
        constraints: dict[tuple[str, ...], PersonDescriptorConstraint] = {
            (posture.value,): PersonDescriptorConstraint(posture=posture)
            for posture in PersonPosture
        }
        constraints[(DescriptorSynonym.LYING.value,)] = PersonDescriptorConstraint(
            posture=PersonPosture.LAYING
        )
        constraints.update(
            {
                phrase: PersonDescriptorConstraint(gesture=gesture)
                for phrase, gesture in cls.gesture_phrases.items()
            }
        )
        constraints.update(
            {
                (color.value,): PersonDescriptorConstraint(clothing_color=color)
                for color in Color
            }
        )
        constraints[(DescriptorSynonym.GREY.value,)] = PersonDescriptorConstraint(
            clothing_color=Color.GRAY
        )
        for item in ClothingItem:
            item_constraint = PersonDescriptorConstraint(clothing_item=item)
            constraints[tuple(item.value.split())] = item_constraint
            constraints[tuple(f"{item.value}s".split())] = item_constraint
        return constraints

    @classmethod
    def parse_descriptor_constraints(
        cls, *, descriptor: str
    ) -> PersonDescriptorConstraint | None:
        """
        :param descriptor: A spoken person descriptor phrase.
        :return: Parsed attribute constraints, or none on unknown or contradictory words.
        """
        tokens = tuple(descriptor.casefold().replace("-", " ").split())
        if not tokens:
            return None
        constraints = cls.phrase_constraints
        max_length = max(len(phrase) for phrase in constraints)
        combined = PersonDescriptorConstraint()
        mentions_person = False
        index = 0
        while index < len(tokens):
            span_limit = min(max_length, len(tokens) - index)
            matched_phrase = next(
                (
                    tokens[index : index + length]
                    for length in range(span_limit, 0, -1)
                    if tokens[index : index + length] in constraints
                ),
                None,
            )
            if matched_phrase is not None:
                merged = combined.combine(other=constraints[matched_phrase])
                if merged is None:
                    return None
                combined = merged
                index += len(matched_phrase)
                continue
            token = tokens[index]
            if token in DescriptorPersonWord:
                mentions_person = True
                index += 1
                continue
            if token in DescriptorConnector:
                index += 1
                continue
            return None
        if not (mentions_person or not combined.is_unconstrained):
            return None
        return combined

    def describe_feature(self, *, feature: PersonFeature) -> str | None:
        """
        :param feature: The requested attribute of this person.
        :return: The spoken feature value, or none when unknown in this state.
        """
        if feature is PersonFeature.NAME:
            return self.name
        if feature is PersonFeature.POSE:
            return self.posture.value if self.posture is not None else None
        if feature is PersonFeature.GESTURE:
            if self.gesture is PersonGesture.NONE:
                return None
            return self.gesture.value
        if self.clothing_color is not None and self.clothing_item is not None:
            return f"{self.clothing_color.value} {self.clothing_item.value}"
        if self.clothing_item is not None:
            return self.clothing_item.value
        return self.clothing_color.value if self.clothing_color is not None else None

    def matches_descriptor(self, *, descriptor: str) -> bool:
        """
        :param descriptor: A person name or spoken attribute description.
        :return: Whether this person matches the name or every described attribute.
        """
        if descriptor.casefold() == self.name.casefold():
            return True
        constraint = self.parse_descriptor_constraints(descriptor=descriptor)
        if constraint is None:
            return False
        if self.name == PersonName.OPERATOR and constraint.is_unconstrained:
            return False
        return constraint.satisfied_by(person=self)


@dataclass(frozen=True, kw_only=True)
class GeneralPurposeServiceRobotState:
    """
    A moment in a map: where the robot is and what it holds, where every object and
    person is, which containers are open, object colors, and the last result.
    """

    robot_location: str
    """
    The identifier of the room or place the robot is at.
    """

    held_object: str | None
    """
    The identifier of the object in the robot's hand, or none while the hand is empty.
    """

    object_locations: dict[str, str]
    """
    The identifier of the place of each object that lies somewhere.
    """

    open_containers: frozenset[str]
    """
    The identifiers of the openable places that are open.
    """

    people: tuple[PersonState, ...]
    """
    The people in the map.
    """

    object_colors: dict[str, str] = field(default_factory=dict)
    """
    Optional color labels keyed by object identifier.
    """

    last_action_result: str | None = None
    """
    The result produced by the most recent counting or feature-inspection step.
    """


class SituationKind(StrEnum):
    """
    What is special about an episode's map.
    """

    CLEAN_MAP = "clean_map"
    """
    The map shows everything that is not inside a closed container, as it is.
    """


@dataclass(frozen=True, kw_only=True)
class EpisodeContext:
    """
    Everything one episode is generated from.
    """

    scene: GeneralPurposeServiceRobotScene
    """
    The map the episode takes place in, with the objects spawned into it.
    """

    truth_state: GeneralPurposeServiceRobotState
    """
    What is true when the episode starts.
    """

    map_state: GeneralPurposeServiceRobotState
    """
    What the robot knows when the episode starts.
    """

    situation: SituationKind
    """
    How the map differs from the truth.
    """

    @cached_property
    def visible_objects(self) -> tuple[SceneObject, ...]:
        """
        The objects the map shows.
        """
        return tuple(
            scene_object
            for scene_object in self.scene.objects
            if scene_object.identifier in self.map_state.object_locations
        )

    @cached_property
    def revealed_entity_identifiers(self) -> frozenset[str]:
        """
        The identifiers the map shows: the rooms, the furniture, the visible objects
        with the places they lie on, and mapped people.
        """
        return frozenset(
            (
                *(room.identifier for room in self.scene.rooms),
                *(place.identifier for place in self.scene.furniture),
                *(scene_object.identifier for scene_object in self.visible_objects),
                *(
                    scene_object.place_identifier
                    for scene_object in self.visible_objects
                ),
                *(
                    person.name
                    for person in self.map_state.people
                    if person.name != PersonName.OPERATOR
                ),
            )
        )


# %% perturbing a scene
@dataclass(kw_only=True)
class SituationPerturber:
    """
    Turns a scene into the truth and the map of one episode.
    """

    @classproperty
    def spawnable_object_classes(cls) -> tuple[type, ...]:
        """
        The annotations of the objects spawned into a map that has none.
        """
        return (Apple, Mug, Cup, Bowl, Bottle, Plate, Spoon)

    def build_episode_context(
        self,
        *,
        scene: GeneralPurposeServiceRobotScene,
        situation: SituationKind,
        random_number_generator: Random,
    ) -> EpisodeContext:
        """
        :param scene: The map of the episode.
        :param situation: How the map differs from the truth.
        :param random_number_generator: Chooses where the robot and the operator are,
            and which objects are spawned.
        :return: The context of an episode where every container is closed, the robot
            starts in a room, the operator stands in a room, and the map omits the
            objects inside closed containers.
        """
        scene = self.spawn_objects(
            scene=scene, random_number_generator=random_number_generator
        )
        truth_state = GeneralPurposeServiceRobotState(
            robot_location=random_number_generator.choice(scene.rooms).identifier,
            held_object=None,
            object_locations={
                scene_object.identifier: scene_object.place_identifier
                for scene_object in scene.objects
            },
            open_containers=frozenset(),
            people=(
                PersonState(
                    name=PersonName.OPERATOR,
                    location=random_number_generator.choice(scene.rooms).identifier,
                ),
            ),
        )
        map_state = replace(
            truth_state,
            object_locations={
                identifier: place_identifier
                for identifier, place_identifier in truth_state.object_locations.items()
                if place_identifier not in scene.openable_place_identifiers
            },
        )
        return EpisodeContext(
            scene=scene,
            truth_state=truth_state,
            map_state=map_state,
            situation=situation,
        )

    def spawn_objects(
        self,
        *,
        scene: GeneralPurposeServiceRobotScene,
        random_number_generator: Random,
    ) -> GeneralPurposeServiceRobotScene:
        """
        :param scene: A map.
        :param random_number_generator: Chooses the objects and the places.
        :return: The scene itself if it has objects or no open supporting furniture,
            else the scene with one to four objects on such furniture.
        """
        spawnable_furniture = tuple(
            place
            for place in scene.furniture
            if place.identifier in scene.supporting_surface_place_identifiers
            and place.identifier not in scene.openable_place_identifiers
        )
        if scene.objects or not spawnable_furniture:
            return scene
        namer = EntityNamer()
        spawned = []
        for _ in range(random_number_generator.randint(1, 4)):
            object_class = random_number_generator.choice(self.spawnable_object_classes)
            name = namer.name_entity(type_name=object_class.__name__)
            spawned.append(
                SceneObject(
                    identifier=name.identifier,
                    label=name.label,
                    place_identifier=random_number_generator.choice(
                        spawnable_furniture
                    ).identifier,
                    category_labels=SceneReader.read_category_labels(
                        annotation_type=object_class
                    ),
                )
            )
        return replace(scene, objects=tuple(spawned))
