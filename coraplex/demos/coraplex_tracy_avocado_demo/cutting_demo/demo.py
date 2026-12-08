"""
Tracy cuts the stem end off an avocado with a knife.

Run with ``python demo.py`` from inside this folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The demos share the modules of the folder above.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import logging
from dataclasses import dataclass

import numpy as np

from knife_demo import (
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
    logging.basicConfig()
    logging.getLogger().setLevel(logging.INFO)
    AvocadoCuttingDemonstration().run()
