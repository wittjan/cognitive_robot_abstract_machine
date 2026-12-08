"""
Tracy cuts the stem end off an avocado with a knife.

Run with ``python -m experiments.avocado_handover_demo.cutting_demo``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.avocado_handover_demo.knife_demo import (
    AvocadoKnifeDemonstration,
    CuttingPlane,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Avocado

# %% the demonstration


@dataclass(kw_only=True)
class AvocadoCuttingDemonstration(AvocadoKnifeDemonstration):
    """
    The knife goes straight down through the avocado lying on the table.
    """

    ros_node_name: str = "avocado_cutting_demo"
    """
    The name of the demonstration's ROS node.
    """

    cut_distance: float = 0.08
    """
    How far from the avocado's base the knife is led through it, in meters.

    The pit ends at 0.069.
    """

    def cutting_planes(self, *, avocado: Avocado) -> list[CuttingPlane]:
        return [
            CuttingPlane(
                center=np.array([0.0, 0.0, self.cut_distance]),
                pitch=-np.pi / 2,
                stroke_length=2
                * self.radius(avocado=avocado, distance=self.cut_distance),
            )
        ]


if __name__ == "__main__":
    AvocadoCuttingDemonstration().run()
