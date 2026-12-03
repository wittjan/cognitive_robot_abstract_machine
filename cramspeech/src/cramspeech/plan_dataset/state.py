"""
What is true in a map and what the robot knows of it: where the robot, the people and the
objects are, and which containers are open.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property
from random import Random
import string

from krrood.entity_query_language.verbalization.morphology import (
    ensure_plural,
    indefinite_article,
)
from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from typing_extensions import TYPE_CHECKING, Callable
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
    ScenePlace,
    SceneReader,
)

if TYPE_CHECKING:
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.world_entity import Body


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


class GuestName(StrEnum):
    """
    The names of the guests of the official RoboCup@Home command generator of 2024.
    """

    ADEL = "Adel"
    """
    A guest called Adel.
    """

    ANGEL = "Angel"
    """
    A guest called Angel.
    """

    AXEL = "Axel"
    """
    A guest called Axel.
    """

    CHARLIE = "Charlie"
    """
    A guest called Charlie.
    """

    JANE = "Jane"
    """
    A guest called Jane.
    """

    JULES = "Jules"
    """
    A guest called Jules.
    """

    MORGAN = "Morgan"
    """
    A guest called Morgan.
    """

    PARIS = "Paris"
    """
    A guest called Paris.
    """

    ROBIN = "Robin"
    """
    A guest called Robin.
    """

    SIMONE = "Simone"
    """
    A guest called Simone.
    """


class DescriptorPersonWord(StrEnum):
    """
    The words that name any person.
    """

    PERSON = "person"
    """
    Any person but the operator, as the official command generator says it.
    """


# %% states
@dataclass(frozen=True, kw_only=True)
class PersonDescription:
    """
    The words for people who share a gesture, posture or clothing.
    """

    singular: str
    """
    The words for one such person, such as *waving person*.
    """

    plural: str
    """
    The words for several, such as *waving persons*.
    """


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
    def gesture_descriptions(cls) -> dict[PersonGesture, PersonDescription]:
        """
        The words of the official command generator for the people of each gesture.
        """
        return {
            PersonGesture.WAVING: PersonDescription(
                singular="waving person", plural="waving persons"
            ),
            PersonGesture.RAISING_LEFT_ARM: PersonDescription(
                singular="person raising their left arm",
                plural="persons raising their left arm",
            ),
            PersonGesture.RAISING_RIGHT_ARM: PersonDescription(
                singular="person raising their right arm",
                plural="persons raising their right arm",
            ),
            PersonGesture.POINTING_LEFT: PersonDescription(
                singular="person pointing to the left",
                plural="persons pointing to the left",
            ),
            PersonGesture.POINTING_RIGHT: PersonDescription(
                singular="person pointing to the right",
                plural="persons pointing to the right",
            ),
        }

    @classproperty
    @memoize
    def posture_descriptions(cls) -> dict[PersonPosture, PersonDescription]:
        """
        The words of the official command generator for the people of each posture.
        """
        return {
            PersonPosture.SITTING: PersonDescription(
                singular="sitting person", plural="sitting persons"
            ),
            PersonPosture.STANDING: PersonDescription(
                singular="standing person", plural="standing persons"
            ),
            PersonPosture.LAYING: PersonDescription(
                singular="lying person", plural="lying persons"
            ),
        }

    @staticmethod
    def describe_clothing(*, color: Color, item: ClothingItem) -> PersonDescription:
        """
        :param color: The color of the clothing.
        :param item: The garment.
        :return: The words for people wearing it, such as *person wearing a red
            jacket* and *people wearing red jackets*.
        """
        clothing = f"{color} {item}"
        return PersonDescription(
            singular=f"person wearing {indefinite_article(clothing)} {clothing}",
            plural=f"people wearing {color} {ensure_plural(item)}",
        )

    @cached_property
    def descriptions(self) -> tuple[PersonDescription, ...]:
        """
        The descriptions that fit the person: their gesture, posture and clothing.
        """
        descriptions = [
            self.gesture_descriptions.get(self.gesture),
            None
            if self.posture is None
            else self.posture_descriptions.get(self.posture),
        ]
        if self.clothing_color is not None and self.clothing_item is not None:
            descriptions.append(
                self.describe_clothing(
                    color=self.clothing_color, item=self.clothing_item
                )
            )
        return tuple(
            description for description in descriptions if description is not None
        )

    @cached_property
    def spoken_names(self) -> frozenset[str]:
        """
        Every word group that singles the person out among others, lower case: the
        name, any person but the operator, and each description, singular and plural.
        """
        anyone = (
            () if self.name == PersonName.OPERATOR else (DescriptorPersonWord.PERSON,)
        )
        return frozenset(
            words.casefold()
            for words in (
                self.name,
                *anyone,
                *(description.singular for description in self.descriptions),
                *(description.plural for description in self.descriptions),
            )
        )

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
        :param descriptor: A name or description of people.
        :return: Whether the words name or describe this person.
        """
        return descriptor.casefold() in self.spoken_names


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

    last_action_result: str | None = None
    """
    The result produced by the most recent counting or feature-inspection step.
    """

    def people_seen(
        self, *, scene: GeneralPurposeServiceRobotScene
    ) -> tuple[PersonState, ...]:
        """
        :param scene: The map.
        :return: The people at the robot's location, or in its room while it stands in a
            room.
        """
        return tuple(
            person
            for person in self.people
            if self.robot_location
            in (person.location, scene.location_rooms.get(person.location))
        )

    def objects_seen(
        self, *, scene: GeneralPurposeServiceRobotScene
    ) -> tuple[SceneObject, ...]:
        """
        :param scene: The map.
        :return: The objects at the robot's location, or in its room while it stands in
            a room, that no closed container hides.
        """
        return tuple(
            scene.objects_by_identifier[identifier]
            for identifier, place in self.object_locations.items()
            if (
                place not in scene.openable_place_identifiers
                or place in self.open_containers
            )
            and self.robot_location in (place, scene.location_rooms.get(place))
        )

    @classmethod
    def from_scene(
        cls,
        *,
        scene: GeneralPurposeServiceRobotScene,
        robot_location: str,
        people: tuple[PersonState, ...],
    ) -> GeneralPurposeServiceRobotState:
        """
        :param scene: The map.
        :param robot_location: The identifier of the room or place the robot is at.
        :param people: The people in the map.
        :return: The state where every object lies on its place of the scene, the
            robot's hand is empty and every container is closed.
        """
        return cls(
            robot_location=robot_location,
            held_object=None,
            object_locations={
                scene_object.identifier: scene_object.place_identifier
                for scene_object in scene.objects
            },
            open_containers=frozenset(),
            people=people,
        )


class SituationKind(StrEnum):
    """
    What is special about an episode's map.
    """

    CLEAN_MAP = "clean_map"
    """
    The map shows everything that is not inside a closed container, as it is.
    """

    OPEN_CONTAINER = "open_container"
    """
    One container that holds objects stands open, and the map shows what it holds.
    """

    STALE_OBJECT_LOCATION = "stale_object_location"
    """
    One object has moved to other furniture since the map was made.
    """

    UNMAPPED_OBJECT = "unmapped_object"
    """
    One object the robot could see is missing from the map.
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

    changed_entity_identifier: str | None = None
    """
    The identifier of the container or object the situation changed, or none on a
    clean map.
    """

    @classmethod
    def from_world(cls, *, world: World, robot_root: Body) -> EpisodeContext:
        """
        :param world: The map the robot acts in.
        :param robot_root: The root body of the robot.
        :return: The context of an instruction given now: the robot and the operator in
            the room the robot stands in, its hand empty, every container closed, and a
            clean map that hides what the closed containers hold.
        :raises UnresolvableRoomMembership: If the robot stands over no single room.
        """
        reader = SceneReader(world=world)
        scene = reader.read_scene()
        robot_location = reader.find_room(body=robot_root).identifier
        truth_state = GeneralPurposeServiceRobotState.from_scene(
            scene=scene,
            robot_location=robot_location,
            people=(PersonState(name=PersonName.OPERATOR, location=robot_location),),
        )
        return cls(
            scene=scene,
            truth_state=truth_state,
            map_state=SituationPerturber.observe_truth(
                scene=scene, truth_state=truth_state
            ),
            situation=SituationKind.CLEAN_MAP,
        )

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
    def listed_objects(self) -> tuple[SceneObject, ...]:
        """
        The objects the map shows, in the order the prompt lists them: by the order of
        the furniture and then the floors they lie on.
        """
        place_order = {
            place.identifier: index
            for index, place in enumerate((*self.scene.furniture, *self.scene.floors))
        }
        return tuple(
            sorted(
                self.visible_objects,
                key=lambda scene_object: place_order[scene_object.place_identifier],
            )
        )

    def spoken_person_names(self, *, instruction: str) -> frozenset[str]:
        """
        :param instruction: What the operator says.
        :return: The names of the people the instruction calls by name.
        """
        spoken_words = {
            word.strip(string.punctuation) for word in instruction.casefold().split()
        }
        return frozenset(
            person.name
            for person in self.truth_state.people
            if person.name.casefold() in spoken_words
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

    minimum_guest_count: int = 2
    """
    The fewest guests placed into a map.
    """

    maximum_guest_count: int = 5
    """
    The most guests placed into a map.
    """

    walking_guest_probability: float = 0.2
    """
    How likely a guest at a piece of furniture walks to another room once met.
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
    ) -> EpisodeContext | None:
        """
        :param scene: The map of the episode.
        :param situation: How the map differs from the truth.
        :param random_number_generator: Chooses where the robot, the operator, the
            guests and the spawned objects are, and what the situation changes.
        :return: The context of an episode where the robot and the operator start in
            rooms, the guests are known only to the truth, and the map omits the objects
            inside closed containers, or none if the scene allows no such situation.
        """
        scene = self.spawn_objects(
            scene=scene, random_number_generator=random_number_generator
        )
        operator = PersonState(
            name=PersonName.OPERATOR,
            location=random_number_generator.choice(scene.rooms).identifier,
        )
        truth_state = GeneralPurposeServiceRobotState.from_scene(
            scene=scene,
            robot_location=random_number_generator.choice(scene.rooms).identifier,
            people=(
                operator,
                *self.spawn_guests(
                    scene=scene, random_number_generator=random_number_generator
                ),
            ),
        )
        context = EpisodeContext(
            scene=scene,
            truth_state=truth_state,
            map_state=replace(
                self.observe_truth(scene=scene, truth_state=truth_state),
                people=(operator,),
            ),
            situation=situation,
        )
        return self.situation_changes[situation](
            context=context, random_number_generator=random_number_generator
        )

    @cached_property
    def situation_changes(
        self,
    ) -> dict[SituationKind, Callable[..., EpisodeContext | None]]:
        """
        The method that turns a clean context into each situation.
        """
        return {
            SituationKind.CLEAN_MAP: self.keep_clean_map,
            SituationKind.OPEN_CONTAINER: self.open_container,
            SituationKind.STALE_OBJECT_LOCATION: self.move_object,
            SituationKind.UNMAPPED_OBJECT: self.unmap_object,
        }

    @staticmethod
    def observe_truth(
        *,
        scene: GeneralPurposeServiceRobotScene,
        truth_state: GeneralPurposeServiceRobotState,
    ) -> GeneralPurposeServiceRobotState:
        """
        :param scene: The map of the episode.
        :param truth_state: What is true.
        :return: The truth without the objects inside closed containers.
        """
        return replace(
            truth_state,
            object_locations={
                identifier: place_identifier
                for identifier, place_identifier in truth_state.object_locations.items()
                if place_identifier not in scene.openable_place_identifiers
                or place_identifier in truth_state.open_containers
            },
        )

    @staticmethod
    def movable_objects(*, context: EpisodeContext) -> tuple[SceneObject, ...]:
        """
        :param context: A clean context.
        :return: The visible objects on furniture that does not open.
        """
        furniture = {place.identifier for place in context.scene.furniture}
        return tuple(
            scene_object
            for scene_object in context.visible_objects
            if scene_object.place_identifier in furniture
            and scene_object.place_identifier
            not in context.scene.openable_place_identifiers
        )

    def keep_clean_map(
        self, *, context: EpisodeContext, random_number_generator: Random
    ) -> EpisodeContext:
        """
        :return: The context unchanged.
        """
        return context

    def open_container(
        self, *, context: EpisodeContext, random_number_generator: Random
    ) -> EpisodeContext | None:
        """
        :return: The context with one container that holds objects open in the truth and
            the map, or none if no container holds objects.
        """
        filled_containers = sorted(
            set(context.truth_state.object_locations.values())
            & context.scene.openable_place_identifiers
        )
        if not filled_containers:
            return None
        container = random_number_generator.choice(filled_containers)
        truth_state = replace(
            context.truth_state, open_containers=frozenset({container})
        )
        return replace(
            context,
            changed_entity_identifier=container,
            truth_state=truth_state,
            map_state=replace(
                self.observe_truth(scene=context.scene, truth_state=truth_state),
                people=context.map_state.people,
            ),
        )

    def move_object(
        self, *, context: EpisodeContext, random_number_generator: Random
    ) -> EpisodeContext | None:
        """
        :return: The context with one visible object moved in the truth to other
            supporting furniture that does not open, or none if there is no such move.
        """
        moves = [
            (scene_object, place)
            for scene_object in self.movable_objects(context=context)
            for place in context.scene.furniture
            if place.identifier in context.scene.supporting_surface_place_identifiers
            and place.identifier not in context.scene.openable_place_identifiers
            and place.identifier != scene_object.place_identifier
        ]
        if not moves:
            return None
        scene_object, place = random_number_generator.choice(moves)
        return replace(
            context,
            changed_entity_identifier=scene_object.identifier,
            truth_state=replace(
                context.truth_state,
                object_locations=context.truth_state.object_locations
                | {scene_object.identifier: place.identifier},
            ),
        )

    def unmap_object(
        self, *, context: EpisodeContext, random_number_generator: Random
    ) -> EpisodeContext | None:
        """
        :return: The context with one visible object left out of the map, or none if
            the map shows no object on furniture that does not open.
        """
        candidates = self.movable_objects(context=context)
        if not candidates:
            return None
        missing = random_number_generator.choice(candidates).identifier
        return replace(
            context,
            changed_entity_identifier=missing,
            map_state=replace(
                context.map_state,
                object_locations={
                    identifier: place_identifier
                    for identifier, place_identifier in (
                        context.map_state.object_locations.items()
                    )
                    if identifier != missing
                },
            ),
        )

    @staticmethod
    def posture_at_location(
        *, scene: GeneralPurposeServiceRobotScene, location: str
    ) -> PersonPosture:
        """
        :param scene: A map.
        :param location: Where a guest waits.
        :return: Sitting on a seat, lying on a bed, and standing anywhere else.
        """
        if location in scene.seat_place_identifiers:
            return PersonPosture.SITTING
        if location in scene.bed_place_identifiers:
            return PersonPosture.LAYING
        return PersonPosture.STANDING

    def spawn_guests(
        self,
        *,
        scene: GeneralPurposeServiceRobotScene,
        random_number_generator: Random,
    ) -> tuple[PersonState, ...]:
        """
        :param scene: A map.
        :param random_number_generator: Chooses the guests, where they are and how
            they look.
        :return: Guests with distinct names in rooms or at furniture people stay at, in
            the posture the place suits, some of whom walk to another room once the
            robot met them at furniture.
        """
        guest_count = random_number_generator.randint(
            self.minimum_guest_count, self.maximum_guest_count
        )
        locations = (
            *scene.rooms,
            *(
                place
                for place in scene.furniture
                if place.identifier in scene.person_place_identifiers
            ),
        )
        guests = []
        for name in random_number_generator.sample(list(GuestName), k=guest_count):
            location = random_number_generator.choice(locations)
            room_identifier = (
                location.room_identifier
                if isinstance(location, ScenePlace)
                else location.identifier
            )
            other_rooms = [
                room.identifier
                for room in scene.rooms
                if room.identifier != room_identifier
            ]
            walks = (
                isinstance(location, ScenePlace)
                and bool(other_rooms)
                and random_number_generator.random() < self.walking_guest_probability
            )
            guests.append(
                PersonState(
                    name=name,
                    location=location.identifier,
                    posture=self.posture_at_location(
                        scene=scene, location=location.identifier
                    ),
                    gesture=random_number_generator.choice(list(PersonGesture)),
                    clothing_color=random_number_generator.choice(list(Color)),
                    clothing_item=random_number_generator.choice(list(ClothingItem)),
                    location_after_meeting=(
                        random_number_generator.choice(other_rooms) if walks else None
                    ),
                )
            )
        return tuple(guests)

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
