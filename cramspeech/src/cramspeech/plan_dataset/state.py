"""
What is true in a map and what the robot knows of it: where the robot, the people and the
objects are, and which containers are open.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property
from random import Random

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
from cramspeech.plan_dataset.plan_language import PersonName
from cramspeech.plan_dataset.scene import (
    EntityNamer,
    GeneralPurposeServiceRobotScene,
    SceneObject,
)


# %% states
@dataclass(frozen=True, kw_only=True)
class PersonState:
    """
    Where a person is.
    """

    name: str
    """
    How plans call the person.
    """

    location: str
    """
    The identifier of the room or place the person is at.
    """


@dataclass(frozen=True, kw_only=True)
class GeneralPurposeServiceRobotState:
    """
    A moment in a map: where the robot is and what it holds, where every object and
    person is, and which containers are open.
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
        The identifiers the map shows: the rooms, the furniture and the visible objects
        with the places they lie on.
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
            name = namer.name_entity(
                type_name=random_number_generator.choice(
                    self.spawnable_object_classes
                ).__name__
            )
            spawned.append(
                SceneObject(
                    identifier=name.identifier,
                    label=name.label,
                    place_identifier=random_number_generator.choice(
                        spawnable_furniture
                    ).identifier,
                )
            )
        return replace(scene, objects=tuple(spawned))
