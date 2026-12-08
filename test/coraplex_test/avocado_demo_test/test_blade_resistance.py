"""
Tests for how ripe the avocado of the knife demonstrations is, and for the force it puts
up against the knife.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from blade_resistance import BladeResistance, CuttingResistance
from cutting_demo.demo import AvocadoCuttingDemonstration
from knife_demo import AvocadoKnifeDemonstration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from peeling_demo.demo import AvocadoPeelingDemonstration
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.qualities.quality import (
    Ripeness,
    RipenessStage,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Avocado,
    CuttingKnife,
)

needs_tracy = pytest.mark.skipif(
    not Tracy.is_description_installed(), reason="Needs Tracy's description"
)

# %% the ripeness


@pytest.mark.parametrize(
    "demonstration_type", [AvocadoCuttingDemonstration, AvocadoPeelingDemonstration]
)
@pytest.mark.parametrize("stage", list(RipenessStage))
def test_the_avocado_is_as_ripe_as_the_demonstration_says(
    demonstration_type: type[AvocadoKnifeDemonstration], stage: RipenessStage
):
    demonstration = demonstration_type(headless=True, ripeness_stage=stage)

    [avocado] = demonstration.build_scene().get_semantic_annotations_by_type(
        semantic_annotation_type=Avocado
    )

    assert avocado.ripeness.stage == stage


# %% the resistance


def test_the_resistance_falls_from_the_start_to_the_end_of_ripening():
    resistance = CuttingResistance(when_hard=1000.0, when_overripe=90.0)

    start, ripe, end = (
        resistance.value_at(ripeness=ripeness)
        for ripeness in (
            Ripeness(value=Ripeness.closed_range(lower=0.0, upper=0.0)),
            Ripeness.from_stage(stage=RipenessStage.RIPE),
            Ripeness(value=Ripeness.closed_range(lower=1.0, upper=1.0)),
        )
    )

    assert [start, end] == pytest.approx(
        [resistance.when_hard, resistance.when_overripe]
    )
    assert start > ripe > end


@needs_tracy
def test_the_edge_in_skin_and_flesh_is_as_long_as_the_avocado_is_wide():
    demonstration = AvocadoCuttingDemonstration(headless=True)
    world = demonstration.build_simulated_world()
    [avocado] = world.get_semantic_annotations_by_type(semantic_annotation_type=Avocado)
    [knife] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=CuttingKnife
    )
    edge_depth = 0.0175
    tool_T_avocado = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        y=-demonstration.cut_distance, z=-edge_depth, roll=-np.pi / 2
    )
    avocado.root.parent_connection.origin = HomogeneousTransformationMatrix3Dimensional(
        knife.get_tool_frame().global_transform.to_np() @ tool_T_avocado.to_np(),
        reference_frame=world.root,
    )
    simulation = demonstration.build_simulation(world=world)
    mujoco.mj_forward(simulation.simulator._mj_model, simulation.simulator._mj_data)
    resistance = BladeResistance(
        avocado=avocado,
        knife=knife,
        simulation=simulation,
        edge_depth=edge_depth,
        edge_reach=0.08,
    )

    skin, flesh, pit = avocado.root.visual
    in_skin, in_flesh, in_pit = (
        np.ptp(resistance.edge_inside(shape=shape), axis=1).sum()
        for shape in (skin, flesh, pit)
    )

    width = 2 * demonstration.radius(
        avocado=avocado, distance=demonstration.cut_distance
    )
    assert in_skin + in_flesh == pytest.approx(width, abs=0.002)
    assert in_flesh > in_skin > 0
    assert in_pit == 0


# %% the knife in the hand


@needs_tracy
def test_the_right_hand_is_closed_around_the_knife_from_the_start():
    world = AvocadoCuttingDemonstration(headless=True).build_simulated_world()

    [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
    [knife] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=CuttingKnife
    )
    hand = tracy.right_arm.end_effector
    closed = hand.get_joint_state_by_type(state_type=GripperState.CLOSE)
    assert [connection.position for connection in closed.connections] == pytest.approx(
        list(closed.target_values)
    )
    assert knife.root.parent_kinematic_structure_entity == hand.tool_frame
