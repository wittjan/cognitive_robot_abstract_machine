"""
Fixtures that build the maps the dataset generator tests run on, once per test session.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from random import Random

import pytest
from cramspeech.plan_dataset.plan_language import PersonName
from cramspeech.plan_dataset.procthor_source import MeshlessProcthorWorldSource
from cramspeech.plan_dataset.scene import (
    GeneralPurposeServiceRobotScene,
    RoomKind,
    SceneObject,
    ScenePlace,
    SceneReader,
    SceneRoom,
)
from cramspeech.plan_dataset.state import (
    ClothingItem,
    Color,
    EpisodeContext,
    GeneralPurposeServiceRobotState,
    PersonGesture,
    PersonPosture,
    PersonState,
    SituationKind,
    SituationPerturber,
)
from semantic_digital_twin.predefined_maps.apartment_environment import (
    ApartmentEnvironment,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.semantic_annotations.semantic_annotations import Apple, Mug


# %% maps
@pytest.fixture(scope="session")
def house_scenes(
    house_sources: list[MeshlessProcthorWorldSource],
) -> list[GeneralPurposeServiceRobotScene]:
    """
    The scenes of the houses of the fixture file.
    """
    return [
        GeneralPurposeServiceRobotScene.from_world(world=source.create_world())
        for source in house_sources
    ]


@pytest.fixture(scope="session")
def kitchen_scene() -> GeneralPurposeServiceRobotScene:
    """
    The scene of the kitchen environment, which has rooms but no objects.
    """
    return GeneralPurposeServiceRobotScene.from_world(
        world=KitchenEnvironment().create_world()
    )


@pytest.fixture(scope="session")
def apartment_scene() -> GeneralPurposeServiceRobotScene:
    """
    The scene of the apartment environment, which has no rooms and no objects.
    """
    return GeneralPurposeServiceRobotScene.from_world(
        world=ApartmentEnvironment().create_world()
    )


# %% episodes
@pytest.fixture
def house_context(
    house_scenes: list[GeneralPurposeServiceRobotScene],
) -> EpisodeContext:
    """
    The context of an episode on the first fixture house, in which the map shows
    objects.
    """
    return SituationPerturber().build_episode_context(
        scene=house_scenes[0],
        situation=SituationKind.CLEAN_MAP,
        random_number_generator=Random(0),
    )


# %% hand-written household
@dataclass(frozen=True, kw_only=True)
class HouseholdScenario:
    """
    A hand-written map with its truth and the identifiers its prompt shows.
    """

    scene: GeneralPurposeServiceRobotScene
    """
    Four rooms with furniture, a closed fridge and three objects.
    """

    truth_state: GeneralPurposeServiceRobotState
    """
    The robot in the living room, the operator in the kitchen, four described people and
    the colors of the objects.
    """

    map_state: GeneralPurposeServiceRobotState
    """
    What the map shows: the truth without the guests and without what lies inside the
    closed fridge.
    """

    revealed_entity_identifiers: frozenset[str]
    """
    Every room, place and visible object, and the people the map shows.
    """

    @property
    def entity_identifiers(self) -> frozenset[str]:
        """
        The identifiers of every room, place, object and person of the truth.
        """
        return frozenset(
            {
                *self.scene.location_identifiers,
                *self.scene.objects_by_identifier,
                *(person.name for person in self.truth_state.people),
            }
        )


@pytest.fixture
def household() -> HouseholdScenario:
    """
    A household with a closed container, colored objects and described people, among
    them one who walks to the bedroom once the robot met them.
    """
    apple_categories = SceneReader.read_category_labels(annotation_type=Apple)
    mug_categories = SceneReader.read_category_labels(annotation_type=Mug)
    scene = GeneralPurposeServiceRobotScene(
        rooms=(
            SceneRoom(identifier="kitchen_1", label="kitchen", kind=RoomKind.KITCHEN),
            SceneRoom(
                identifier="living_room_1",
                label="living room",
                kind=RoomKind.LIVING_ROOM,
            ),
            SceneRoom(identifier="bedroom_1", label="bedroom", kind=RoomKind.BEDROOM),
            SceneRoom(identifier="office_1", label="office", kind=RoomKind.OFFICE),
        ),
        furniture=(
            ScenePlace(
                identifier="fridge_1", label="fridge", room_identifier="kitchen_1"
            ),
            ScenePlace(
                identifier="kitchen_table_1",
                label="kitchen table",
                room_identifier="kitchen_1",
            ),
            ScenePlace(
                identifier="trash_can_1",
                label="trash can",
                room_identifier="kitchen_1",
            ),
            ScenePlace(
                identifier="sofa_1", label="sofa", room_identifier="living_room_1"
            ),
            ScenePlace(
                identifier="shelf_1", label="shelf", room_identifier="living_room_1"
            ),
            ScenePlace(identifier="bed_1", label="bed", room_identifier="bedroom_1"),
            ScenePlace(
                identifier="armchair_1", label="armchair", room_identifier="office_1"
            ),
        ),
        floors=(
            ScenePlace(
                identifier="floor_kitchen", label="floor", room_identifier="kitchen_1"
            ),
        ),
        objects=(
            SceneObject(
                identifier="apple_1",
                label="apple",
                place_identifier="kitchen_table_1",
                category_labels=apple_categories,
            ),
            SceneObject(
                identifier="apple_2",
                label="apple",
                place_identifier="fridge_1",
                category_labels=apple_categories,
            ),
            SceneObject(
                identifier="mug_1",
                label="mug",
                place_identifier="kitchen_table_1",
                category_labels=mug_categories,
            ),
        ),
        openable_place_identifiers=frozenset({"fridge_1"}),
        supporting_surface_place_identifiers=frozenset(
            {"kitchen_table_1", "sofa_1", "shelf_1", "bed_1"}
        ),
        seat_place_identifiers=frozenset({"sofa_1", "armchair_1"}),
    )
    truth_state = GeneralPurposeServiceRobotState(
        robot_location="living_room_1",
        held_object=None,
        object_locations={
            scene_object.identifier: scene_object.place_identifier
            for scene_object in scene.objects
        },
        open_containers=frozenset(),
        people=(
            PersonState(name=PersonName.OPERATOR, location="kitchen_1"),
            PersonState(
                name="alice",
                location="living_room_1",
                posture=PersonPosture.SITTING,
                gesture=PersonGesture.RAISING_LEFT_ARM,
                clothing_color=Color.BLUE,
                clothing_item=ClothingItem.T_SHIRT,
            ),
            PersonState(
                name="bob",
                location="bed_1",
                posture=PersonPosture.LAYING,
                gesture=PersonGesture.POINTING_LEFT,
                clothing_color=Color.RED,
                clothing_item=ClothingItem.JACKET,
            ),
            PersonState(
                name="charlie",
                location="sofa_1",
                posture=PersonPosture.STANDING,
                gesture=PersonGesture.WAVING,
                clothing_color=Color.GRAY,
                clothing_item=ClothingItem.SHIRT,
            ),
            PersonState(
                name="emma",
                location="armchair_1",
                location_after_meeting="bedroom_1",
            ),
        ),
    )
    return HouseholdScenario(
        scene=scene,
        truth_state=truth_state,
        map_state=replace(
            SituationPerturber.observe_truth(scene=scene, truth_state=truth_state),
            people=tuple(
                person
                for person in truth_state.people
                if person.name == PersonName.OPERATOR
            ),
        ),
        revealed_entity_identifiers=frozenset(
            {
                *(room.identifier for room in scene.rooms),
                *(place.identifier for place in scene.furniture),
                "apple_1",
                "mug_1",
                "alice",
                "charlie",
            }
        ),
    )


@pytest.fixture
def household_context(household: HouseholdScenario) -> EpisodeContext:
    """
    The household as an episode on a clean map, which shows no guests and nothing inside
    the closed fridge.
    """
    return EpisodeContext(
        scene=household.scene,
        truth_state=household.truth_state,
        map_state=household.map_state,
        situation=SituationKind.CLEAN_MAP,
    )
