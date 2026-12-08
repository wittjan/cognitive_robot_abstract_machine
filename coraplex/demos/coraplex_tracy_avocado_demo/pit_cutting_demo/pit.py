"""
Cutting an avocado down to its pit in a running MuJoCo simulation, and pushing on.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from cramph.data_types import ObservationStateValue
from cramph.monitors import CountSimulationTimeSeconds
from cutting import KnifeCut
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Avocado,
    CuttingKnife,
)

logger = logging.getLogger(__name__)

# %% the blade on the pit


@dataclass(kw_only=True)
class PitContact:
    """
    The contact between a knife and the pit, the only part of an avocado it collides
    with.
    """

    avocado: Avocado
    """
    The avocado with the pit.
    """

    knife: CuttingKnife
    """
    The knife.
    """

    simulation: MujocoSim
    """
    The physics the two are in.
    """

    @property
    def force(self) -> float:
        """
        :return: How hard the knife and the pit press on each other, in newtons.
        """
        names = self.simulation.synchronizer.element_names
        contacts = self.simulation.simulator.get_contact_points(
            body_names=[
                names.element_name(entity=self.knife.root),
                names.element_name(entity=self.avocado.root),
            ],
            including_children=False,
        ).result
        return float(sum(contact["normalForce"] for contact in contacts))


# %% cutting down to the pit


@dataclass(eq=False, repr=False, kw_only=True)
class CutToPit(KnifeCut):
    """
    Succeeds once the knife presses on the pit, and then leaves the cut the blade made
    in the skin and the flesh.
    """

    contact: PitContact
    """
    The contact between the knife and the pit.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        :return: Whether the knife presses on the pit.
        """
        if self.contact.force > 0:
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE

    def cut_avocado(self) -> None:
        """
        Takes the room the knife fills out of the skin and the flesh.
        """
        avocado = self.avocado.root
        [knife_shape] = self.knife.root.visual
        avocado_T_knife = self.context.world.compute_forward_kinematics_np(
            root=avocado, tip=self.knife.root
        )
        blade = self.solid(shape=knife_shape).transform(avocado_T_knife[:3])
        skin, flesh, pit = avocado.visual
        self.replace_shapes(
            body=avocado,
            visual=[
                *(
                    self.shape(solid=self.solid(shape=part) - blade, like=part)
                    for part in (skin, flesh)
                ),
                pit,
            ],
            collision=list(avocado.collision),
        )
        self.update_physics(bodies=[avocado])
        logger.info("The knife has reached the pit")


# %% not stopping there


@dataclass(eq=False, repr=False, kw_only=True)
class PushOnPit(CountSimulationTimeSeconds):
    """
    Lets the knife push on for a while, and measures what that does.
    """

    contact: PitContact
    """
    The contact between the knife and the pit.
    """

    arm: Arm
    """
    The arm with the knife.
    """

    largest_force: float = field(init=False, default=0.0)
    """
    The largest force between the knife and the pit so far, in newtons.
    """

    positions_at_start: np.ndarray = field(init=False)
    """
    Where the knife's tool frame and the avocado were when the pushing started, one row
    each, in the world.
    """

    def on_start(self) -> None:
        """
        Extends :meth:`CountSimulationTimeSeconds.on_start` by remembering where the
        knife and the avocado are.
        """
        super().on_start()
        self.largest_force = 0.0
        self.positions_at_start = self.positions()

    def on_tick(self) -> ObservationStateValue | None:
        """
        Extends :meth:`CountSimulationTimeSeconds.on_tick` by measuring the force.
        """
        self.largest_force = max(self.largest_force, self.contact.force)
        return super().on_tick()

    def on_end(self) -> None:
        """
        Ends the pushing, and logs what it did.
        """
        self.release_pressure()
        knife, avocado = 1000 * np.linalg.norm(
            self.positions() - self.positions_at_start, axis=1
        )
        logger.info(
            "Pushing on for %.1f s: up to %.0f N on the pit, the knife moved %.1f mm and "
            "the avocado %.1f mm",
            self.seconds,
            self.largest_force,
            knife,
            avocado,
        )

    def release_pressure(self) -> None:
        """
        Commands the arm to where it is.

        Its servos would otherwise rush to where the blocked knife was commanded to.
        """
        set_points = self.contact.simulation.synchronizer._position_set_points
        for connection in self.arm.active_connections:
            set_points[connection.raw_dof.id] = float(connection.position)

    def positions(self) -> np.ndarray:
        """
        :return: Where the knife's tool frame and the avocado are now, one row each, in
            the world.
        """
        return np.array(
            [
                body.global_transform.to_np()[:3, 3]
                for body in (
                    self.contact.knife.get_tool_frame(),
                    self.contact.avocado.root,
                )
            ]
        )
