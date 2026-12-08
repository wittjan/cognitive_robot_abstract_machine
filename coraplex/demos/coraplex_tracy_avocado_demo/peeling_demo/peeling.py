"""
Peeling an avocado in a running MuJoCo simulation, where a knife goes under its skin.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from cutting import CutThrough
from semantic_digital_twin.semantic_annotations.semantic_annotations import AvocadoPeel

logger = logging.getLogger(__name__)

# %% peeling where the knife goes


@dataclass(eq=False, repr=False, kw_only=True)
class PeelOff(CutThrough):
    """
    Cuts a strip of peel off, which is a part of the avocado until the knife is through.
    """

    @property
    def strip(self) -> AvocadoPeel:
        """
        :return: The strip of peel that :attr:`cut_off` is the body of.
        """
        [strip] = [
            peel
            for peel in self.context.world.get_semantic_annotations_by_type(
                semantic_annotation_type=AvocadoPeel
            )
            if peel.root == self.cut_off
        ]
        return strip

    def on_start(self) -> None:
        """
        Extends :meth:`CutThrough.on_start` by making the strip a part of the avocado.
        """
        super().on_start()
        super().release_cut_off()
        with self.physics_unchanged(), self.context.world.modify_world():
            self.avocado.add(part=self.strip)
        self.log_strip(event="Peel attached")

    def split_avocado(self) -> None:
        """
        Extends :meth:`CutThrough.split_avocado` by logging what became of the strip.
        """
        super().split_avocado()
        self.log_strip(event="Peel removed")

    def log_strip(self, *, event: str) -> None:
        """
        Logs how the world describes the avocado and the strip.

        :param event: What just happened to the strip.
        """
        shapes = len(self.cut_off.visual)
        mass = self.cut_off.inertial.mass * 1000 if shapes else 0.0
        logger.info(
            "%s: avocado.parts = %s, body %s hangs from '%s', %d shapes, %.2f g",
            event,
            [part.root.name.name for part in self.avocado.parts],
            self.cut_off.name.name,
            self.cut_off.parent_kinematic_structure_entity.name.name,
            shapes,
            mass,
        )

    def release_cut_off(self) -> None:
        """
        Differs from :meth:`CutThrough.release_cut_off` in removing the strip from the
        parts of the avocado, which leaves it where it is.
        """
        with self.physics_unchanged(), self.context.world.modify_world():
            self.avocado.remove(part=self.strip)

    @contextmanager
    def physics_unchanged(self) -> Iterator[None]:
        """
        Keeps the physics from taking over a change of the world's structure, since the
        strip is a free body there all along.
        """
        self.simulation.synchronizer.pause()
        yield
        self.simulation.synchronizer.resume()
