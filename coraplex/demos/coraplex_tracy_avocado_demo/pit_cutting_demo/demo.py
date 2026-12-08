"""
Tracy cuts an avocado down to its pit with a knife, and does not stop there.

Run with ``python demo.py`` from inside this folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The demos share the modules of the folder above.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import logging
from dataclasses import dataclass
from enum import IntFlag

from cramph.composites import Sequence, TryAll
from knife_demo import AvocadoKnifeDemonstration, CuttingPlane
from pit_cutting_demo.pit import CutToPit, PitContact, PushOnPit
from semantic_digital_twin.adapters.multi_sim import ContactCategories, MujocoGeom
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import Avocado
from semantic_digital_twin.world import World

# %% what the blade collides with


class KnifeContactCategories(IntFlag):
    """
    The contact categories of this demonstration, next to those of
    :class:`ContactCategories`.
    """

    BLADE = 2
    """
    What only the pit accepts, so the blade goes through everything else.
    """


# %% the demonstration


@dataclass(kw_only=True)
class AvocadoPitCuttingDemonstration(AvocadoKnifeDemonstration):
    """
    The knife goes straight down into the lying avocado until it meets the pit, pushes on
    against it, and is drawn out again.
    """

    ros_node_name: str = "avocado_pit_cutting_demo"
    """
    The name of the demonstration's ROS node.
    """

    pushing_duration: float = 3.0
    """
    How long the knife pushes on once it met the pit, in seconds.

    The plan gives up after 5 seconds without progress.
    """

    def build_simulated_world(self) -> World:
        """
        Differs from :meth:`AvocadoKnifeDemonstration.build_simulated_world` in letting
        the knife collide with the pit.
        """
        world = super().build_simulated_world()
        [avocado] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Avocado
        )
        pit = avocado.root.visual[-1].get_simulator_property_of_type(
            property_type=MujocoGeom
        )
        pit.contact_affinity |= KnifeContactCategories.BLADE
        knife = world.get_body_by_name(name=self.knife.name)
        [blade] = knife.visual
        blade.add_simulator_property(
            simulator_property=MujocoGeom(
                contact_type=ContactCategories(KnifeContactCategories.BLADE),
                contact_affinity=ContactCategories.NONE,
            )
        )
        with world.modify_world():
            knife.update_shapes(visual=knife.visual, collision=knife.visual)
        return world

    def cutting_planes(self, *, avocado: Avocado) -> list[CuttingPlane]:
        pit_center = avocado.root.visual[-1].local_frame_bounding_box.center
        return [self.crosswise_plane(avocado=avocado, distance=float(pit_center.z))]

    def cut(
        self, *, avocado: Avocado, arm: Arm, plane: CuttingPlane, index: int
    ) -> Sequence:
        stroke = self.stroke(avocado=avocado, arm=arm, index=index)
        contact = PitContact(
            avocado=avocado, knife=stroke.tool, simulation=self.simulation
        )
        return Sequence(
            nodes=[
                TryAll(
                    nodes=[
                        stroke,
                        Sequence(
                            nodes=[
                                CutToPit(
                                    avocado=avocado,
                                    knife=stroke.tool,
                                    simulation=self.simulation,
                                    densities=self.densities(avocado=avocado),
                                    contact=contact,
                                ),
                                PushOnPit(
                                    contact=contact,
                                    arm=arm,
                                    seconds=self.pushing_duration,
                                ),
                            ]
                        ),
                    ]
                ),
                self.move_knife_to_stroke(
                    world=avocado.root._world, plane=plane, index=index
                ),
            ]
        )


if __name__ == "__main__":
    logging.basicConfig()
    logging.getLogger().setLevel(logging.INFO)
    AvocadoPitCuttingDemonstration().run()
