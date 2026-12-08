"""
Tests for the knife that cuts down to the avocado's pit and pushes on.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import pytest

from cramph.context import StatechartContext
from cramph.statechart import Statechart
from pit_cutting_demo.demo import AvocadoPitCuttingDemonstration
from pit_cutting_demo.pit import CutToPit, PushOnPit
from semantic_digital_twin.callbacks.callback import StateChangeCallback
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Avocado,
    CuttingKnife,
)
from semantic_digital_twin.world import World

from .test_demo import runs_the_physics

# %% recording the knife


@dataclass(eq=False, kw_only=True)
class KnifeHeights(StateChangeCallback):
    """
    Records how high the knife has been.
    """

    heights: list[float] = field(default_factory=list)
    """
    The height of the knife's tool frame after every change of the world's state.
    """

    def on_state_change(self, **kwargs) -> None:
        [knife] = self._world.get_semantic_annotations_by_type(
            semantic_annotation_type=CuttingKnife
        )
        self.heights.append(float(knife.get_tool_frame().global_transform.z))


@dataclass(kw_only=True)
class RecordedPitCutting(AvocadoPitCuttingDemonstration):
    """
    The cut down to the pit, keeping its statechart and the heights of the knife.
    """

    statechart: Statechart | None = field(init=False, default=None)
    """
    The statechart the demonstration performs, once it was built.
    """

    knife_heights: KnifeHeights | None = field(init=False, default=None)
    """
    How high the knife has been, once the demonstration ran.
    """

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        self.statechart = super().build_statechart(context=context)
        return self.statechart

    @contextmanager
    def segment_events(self, *, world: World) -> Iterator[None]:
        self.knife_heights = KnifeHeights(_world=world)
        yield
        self.knife_heights.stop()


# %% the cut


@runs_the_physics
def test_the_pit_stops_the_knife_that_pushes_on():
    demonstration = RecordedPitCutting(headless=True)
    [whole] = demonstration.build_scene().get_semantic_annotations_by_type(
        semantic_annotation_type=Avocado
    )

    world = demonstration.run()

    [cut_to_pit] = demonstration.statechart.get_nodes_by_type(node_type=CutToPit)
    [push_on_pit] = demonstration.statechart.get_nodes_by_type(node_type=PushOnPit)
    assert push_on_pit.largest_force > cut_to_pit.resistance.largest_force
    avocado_height = push_on_pit.positions_at_start[1, 2]
    lowest_edge = min(demonstration.knife_heights.heights) - cut_to_pit.edge_depth
    assert lowest_edge > avocado_height
    [avocado] = world.get_semantic_annotations_by_type(semantic_annotation_type=Avocado)
    (skin, flesh, pit), (whole_skin, whole_flesh, whole_pit) = (
        [abs(shape.mesh.volume) for shape in annotation.root.visual]
        for annotation in (avocado, whole)
    )
    assert skin < whole_skin
    assert flesh < whole_flesh
    assert pit == pytest.approx(whole_pit)
