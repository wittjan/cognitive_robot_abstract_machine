"""
Tracy peels strips of skin off an avocado with a knife.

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

from cutting import CutThrough
from knife_demo import (
    AvocadoKnifeDemonstration,
    CuttingPlane,
)
from peeling_demo.peeling import PeelOff
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Avocado,
    AvocadoPeel,
)
from semantic_digital_twin.world import World

# %% the demonstration


@dataclass(kw_only=True)
class AvocadoPeelingDemonstration(AvocadoKnifeDemonstration):
    """
    The knife lies flat and goes from the stem towards the holding hand, close under the
    skin.

    The left hand turns the avocado to the next strip after each one.
    """

    ros_node_name: str = "avocado_peeling_demo"
    """
    The name of the demonstration's ROS node.
    """

    cut_through_type: type[CutThrough] = PeelOff
    """
    What happens to the avocado where the knife goes through it.
    """

    cutting_height: float = 0.1
    """
    How high above the table the avocado is peeled, in meters, so that it can be turned
    and the strips fall off.
    """

    lifting_height: float = 0.35
    """
    How high the avocado is lifted in the end, in meters, so that the turned hand stays
    clear of the table.
    """

    final_turn: float = np.radians(125)
    """
    How far the avocado is turned in the end, in radians, so that the last strip falls
    off.
    """

    number_of_strips: int = 3
    """
    How many strips are peeled off.
    """

    strip_angle: float = np.radians(35)
    """
    How far the avocado is turned from one strip to the next, in radians.
    """

    strip_start: float = 0.108
    """
    Where a strip starts, near the stem, in meters from the avocado's base.
    """

    strip_end: float = 0.047
    """
    Where a strip ends, in meters from the avocado's base.

    The holding fingers reach to
    0.039.
    """

    def build_simulated_world(self) -> World:
        """
        Differs from :meth:`AvocadoKnifeDemonstration.build_simulated_world` in making
        every body that will be cut off a strip of peel.
        """
        world = super().build_simulated_world()
        with world.modify_world():
            world.add_semantic_annotations(
                semantic_annotations=[
                    AvocadoPeel(
                        root=world.get_body_by_name(name=f"avocado_slice_{index}")
                    )
                    for index in range(self.number_of_strips)
                ]
            )
        return world

    def cutting_planes(self, *, avocado: Avocado) -> list[CuttingPlane]:
        start, end = (
            np.array([-self.radius(avocado=avocado, distance=distance), 0.0, distance])
            for distance in (self.strip_start, self.strip_end)
        )
        stroke = start - end
        return [
            CuttingPlane(
                center=(start + end) / 2,
                pitch=float(np.arctan2(stroke[0], stroke[2])),
                stroke_length=float(np.linalg.norm(stroke)),
                turn=index * self.strip_angle,
            )
            for index in range(self.number_of_strips)
        ]


if __name__ == "__main__":
    logging.basicConfig()
    logging.getLogger().setLevel(logging.INFO)
    AvocadoPeelingDemonstration().run()
