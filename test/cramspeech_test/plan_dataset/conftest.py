"""
Fixtures that build the maps the dataset generator tests run on, once per test session.
"""

from __future__ import annotations

from random import Random

import pytest
from cramspeech.plan_dataset.procthor_source import MeshlessProcthorWorldSource
from cramspeech.plan_dataset.scene import GeneralPurposeServiceRobotScene
from cramspeech.plan_dataset.state import (
    EpisodeContext,
    SituationKind,
    SituationPerturber,
)
from semantic_digital_twin.predefined_maps.apartment_environment import (
    ApartmentEnvironment,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment

from ..dataset.dataset_files import HouseFile


# %% maps
@pytest.fixture(scope="session")
def house_sources() -> list[MeshlessProcthorWorldSource]:
    """
    The sources of the houses of the fixture file.
    """
    return MeshlessProcthorWorldSource.read_houses(file_path=HouseFile.HANDMADE_HOUSES)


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
