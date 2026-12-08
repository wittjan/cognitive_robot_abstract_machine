"""
Tests for Tracy's arms handing over an avocado in MuJoCo, held by friction alone.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta

import mujoco
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from coraplex.plans.failures import MotionExceededSimulationTimeLimit
from experiments.avocado_handover_demo.cutting_demo import AvocadoCuttingDemonstration
from experiments.avocado_handover_demo.demo import AvocadoHandoverDemonstration
from experiments.avocado_handover_demo.in_air_demo import (
    AvocadoInAirHandoverDemonstration,
)
from experiments.avocado_handover_demo.peeling_demo import (
    AvocadoPeelingDemonstration,
)
from experiments.avocado_handover_demo.scene import AvocadoDemonstration, SceneFile
from semantic_digital_twin.callbacks.callback import StateChangeCallback
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Avocado,
    AvocadoPeel,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from ...pytest_environment import runs_in_continuous_integration

# %% the avocado


def inertia_tensor(*, model: mujoco.MjModel, body_name: str) -> np.ndarray:
    """
    :return: The inertia of the body about its center of mass, along the body's own axes,
        which does not depend on the order MuJoCo lists the principal axes in.
    """
    body = model.body(body_name)
    axes = Rotation.from_quat(body.iquat, scalar_first=True).as_matrix()
    return axes @ np.diag(body.inertia) @ axes.T


def test_the_simulated_avocado_weighs_what_its_model_weighs():
    demonstration = AvocadoHandoverDemonstration(headless=True)
    world = demonstration.build_scene()
    [avocado] = world.get_semantic_annotations_by_type(semantic_annotation_type=Avocado)
    name = avocado.root.name.name

    simulation = demonstration.build_simulation(world=world)

    simulated = simulation.simulator._mj_model
    modelled = mujoco.MjModel.from_xml_path(str(SceneFile.SOLID_AVOCADO))
    assert simulated.body(name).mass == pytest.approx(modelled.body(name).mass)
    assert simulated.body(name).ipos == pytest.approx(modelled.body(name).ipos)
    assert inertia_tensor(model=simulated, body_name=name) == pytest.approx(
        inertia_tensor(model=modelled, body_name=name), abs=1e-9
    )


# %% the handover

runs_the_physics = pytest.mark.skipif(
    not runs_in_continuous_integration() or not Tracy.is_description_installed(),
    reason="MuJoCo tests only run in CI, and need Tracy's description",
)


@runs_the_physics
@pytest.mark.parametrize(
    "demonstration_type",
    [AvocadoHandoverDemonstration, AvocadoInAirHandoverDemonstration],
)
def test_the_avocado_ends_on_the_side_of_the_right_arm(
    demonstration_type: type[AvocadoDemonstration],
):
    demonstration = demonstration_type(headless=True)

    world = demonstration.run()

    [avocado] = world.get_semantic_annotations_by_type(semantic_annotation_type=Avocado)
    [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
    position = avocado.root.global_transform.to_np()[:3, 3]
    lowest_point = (
        avocado.root.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        )
        .bounding_box()
        .min_z
    )
    assert [position[0], position[1], lowest_point] == pytest.approx(
        [demonstration.avocado_x, -demonstration.side_distance, tracy.table.top_z],
        abs=0.01,
    )


@dataclass(eq=False, kw_only=True)
class AvocadoPath(StateChangeCallback):
    """
    Records where the avocado has been.
    """

    positions: list[np.ndarray] = field(default_factory=list)
    """
    The position of the avocado's base after every change of the world's state.
    """

    def on_state_change(self, **kwargs) -> None:
        [avocado] = self._world.get_semantic_annotations_by_type(
            semantic_annotation_type=Avocado
        )
        self.positions.append(avocado.root.global_transform.to_np()[:3, 3])


@dataclass(kw_only=True)
class RecordedInAirHandover(AvocadoInAirHandoverDemonstration):
    """
    The handover in the air, recording the path of the avocado.
    """

    path: AvocadoPath | None = field(init=False, default=None)
    """
    Where the avocado has been, once the demonstration ran.
    """

    @contextmanager
    def segment_events(self, *, world: World) -> Iterator[None]:
        self.path = AvocadoPath(_world=world)
        yield
        self.path.stop()


@runs_the_physics
def test_the_avocado_is_handed_over_above_the_table():
    demonstration = RecordedInAirHandover(headless=True)

    world = demonstration.run()

    [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
    lowest_between_the_arms = min(
        position[2]
        for position in demonstration.path.positions
        if abs(position[1]) < 0.01
    )
    assert (
        lowest_between_the_arms > tracy.table.top_z + demonstration.handover_height / 2
    )


# %% the cut


def lowest_point(*, world: World, body_name: str) -> float:
    """
    :return: The height of the lowest point of the body above the world's root.
    """
    body = world.get_body_by_name(name=body_name)
    [hull] = body.collision
    points = trimesh.transform_points(hull.mesh.vertices, body.global_transform.to_np())
    return points[:, 2].min()


def extent_along_the_long_axis(*, body: Body) -> list[float]:
    """
    :return: Where the skin of the body starts and ends, measured from the base of the
        whole avocado.
    """
    heights = body.visual[0].mesh.vertices[:, 2]
    return [heights.min(), heights.max()]


@runs_the_physics
@pytest.mark.parametrize("cut_distance", [0.08, 0.09])
def test_the_avocado_is_cut_where_the_knife_goes(cut_distance: float):
    demonstration = AvocadoCuttingDemonstration(
        headless=True, cut_distance=cut_distance
    )
    [whole] = demonstration.build_scene().get_semantic_annotations_by_type(
        semantic_annotation_type=Avocado
    )
    base, stem = extent_along_the_long_axis(body=whole.root)

    world = demonstration.run()

    rest = world.get_body_by_name(name="avocado")
    cut_off = world.get_body_by_name(name="avocado_slice_0")
    assert extent_along_the_long_axis(body=rest) == pytest.approx(
        [base, cut_distance], abs=0.001
    )
    assert extent_along_the_long_axis(body=cut_off) == pytest.approx(
        [cut_distance, stem], abs=0.001
    )
    assert rest.inertial.mass + cut_off.inertial.mass == pytest.approx(
        whole.root.inertial.mass, rel=0.001
    )
    [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
    table_height = tracy.table.top_z
    assert lowest_point(world=world, body_name="avocado_slice_0") == pytest.approx(
        table_height, abs=0.002
    )
    assert lowest_point(world=world, body_name="avocado") == pytest.approx(
        table_height + demonstration.lifting_height, abs=0.01
    )


@dataclass(kw_only=True)
class CutLedThroughThePit(AvocadoCuttingDemonstration):
    """
    The cut led through the middle of the avocado, keeping the world of a run that
    fails.
    """

    cut_distance: float = 0.05
    """
    How far from the avocado's base the knife is led through it, in meters.
    """

    world: World | None = field(init=False, default=None)
    """
    The world the demonstration acts on, once it runs.
    """

    @contextmanager
    def segment_events(self, *, world: World) -> Iterator[None]:
        self.world = world
        yield


@runs_the_physics
def test_the_avocado_stays_whole_when_the_knife_meets_the_pit():
    demonstration = CutLedThroughThePit(
        headless=True, simulation_time_per_action=timedelta(seconds=5)
    )

    with pytest.raises(MotionExceededSimulationTimeLimit):
        demonstration.run()

    cut_off = demonstration.world.get_body_by_name(name="avocado_slice_0")
    assert len(cut_off.visual) == 0


# %% the peeling


@runs_the_physics
def test_every_strip_of_peel_is_separated_from_the_avocado():
    demonstration = AvocadoPeelingDemonstration(headless=True)
    [whole] = demonstration.build_scene().get_semantic_annotations_by_type(
        semantic_annotation_type=Avocado
    )

    world = demonstration.run()

    [avocado] = world.get_semantic_annotations_by_type(semantic_annotation_type=Avocado)
    [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
    strips = [
        strip.root
        for strip in world.get_semantic_annotations_by_type(
            semantic_annotation_type=AvocadoPeel
        )
    ]
    assert avocado.parts == []
    assert [strip.parent_kinematic_structure_entity for strip in strips] == [
        world.root
    ] * demonstration.number_of_strips
    assert [
        lowest_point(world=world, body_name=strip.name.name) for strip in strips
    ] == pytest.approx([tracy.table.top_z] * len(strips), abs=0.002)
    assert avocado.root.inertial.mass + sum(
        strip.inertial.mass for strip in strips
    ) == pytest.approx(whole.root.inertial.mass, rel=0.001)
