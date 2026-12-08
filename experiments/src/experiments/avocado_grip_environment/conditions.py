"""
What differs between the avocados of two episodes, and how a simulation takes it on.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from experiments.avocado_grip_environment import avocado_physics
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.semantic_annotations.qualities.quality import (
    Ripeness,
    RipenessStage,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Avocado

# %% the avocado of a simulation


@dataclass(kw_only=True)
class SimulatedAvocado:
    """
    The avocado of a simulation, with what the model made of it before any conditions
    were applied.
    """

    avocado: Avocado
    """
    The semantic annotation of the avocado.
    """

    body_index: int
    """
    The index of the avocado's body in the MuJoCo model.
    """

    geom_indices: np.ndarray
    """
    The indices of the geoms of the avocado's body in the MuJoCo model.
    """

    modelled_mass: float
    """
    The mass of the avocado's body as modelled, in kilograms.
    """

    modelled_inertia: np.ndarray
    """
    The principal moments of inertia of the avocado's body as modelled.
    """

    @classmethod
    def from_simulation(cls, *, simulation: MujocoSim) -> SimulatedAvocado:
        """
        :param simulation: A simulation whose avocado still has its modelled mass.
        :return: The avocado of the simulation.
        """
        [avocado] = simulation.world.get_semantic_annotations_by_type(
            semantic_annotation_type=Avocado
        )
        model = simulation.simulator._mj_model
        body_name = simulation.synchronizer.element_names.element_name(
            entity=avocado.root
        )
        body_index = model.body(body_name).id
        return cls(
            avocado=avocado,
            body_index=body_index,
            geom_indices=np.flatnonzero(model.geom_bodyid == body_index),
            modelled_mass=float(model.body_mass[body_index]),
            modelled_inertia=model.body_inertia[body_index].copy(),
        )


# %% the conditions


@dataclass(kw_only=True)
class AvocadoConditions:
    """
    What differs between the avocados of two episodes.
    """

    firmness: float
    """
    The force that presses the fruit in by the standard press depth, in newtons.
    """

    mass: float
    """
    The mass of the avocado, in kilograms.
    """

    friction: float
    """
    The sliding friction of the avocado's skin.
    """

    offset_x: float = 0.0
    """
    How far the avocado lies behind where the hand expects it, along the world's x axis,
    in meters.
    """

    offset_y: float = 0.0
    """
    How far the avocado lies to the left of where the hand expects it, along the world's
    y axis, in meters.
    """

    @classproperty
    def standard_press_depth(cls) -> float:
        """
        How deep the standard press goes into an avocado of any firmness, in meters.
        """
        return 0.01

    @classproperty
    def boundary_firmness(cls) -> dict[float, float]:
        """
        The firmness at the start of ripening, where the ripe stage and the overripe
        stage begin and at the end of ripening, in newtons, by their position on the
        ripeness scale.
        """
        return {
            Ripeness.scale.lower: 200.0,
            RipenessStage.RIPE.value.lower: 40.0,
            RipenessStage.OVERRIPE.value.lower: 10.0,
            Ripeness.scale.upper: 7.0,
        }

    @classmethod
    def sample(
        cls,
        *,
        random_generator: np.random.Generator,
        lightest: float = 0.15,
        heaviest: float = 0.35,
        lowest_friction: float = 0.3,
        highest_friction: float = 1.0,
        largest_offset: float = 0.005,
    ) -> AvocadoConditions:
        """
        :param random_generator: The source of randomness.
        :param lightest: The least mass of an avocado, in kilograms.
        :param heaviest: The greatest mass of an avocado, in kilograms.
        :param lowest_friction: The least sliding friction of an avocado.
        :param highest_friction: The greatest sliding friction of an avocado.
        :param largest_offset: How far an avocado lies from where the hand expects it
            along either axis at most, in meters.
        :return: The conditions of an avocado drawn at random.
        """
        return cls(
            firmness=float(avocado_physics.sample_firmness(rng=random_generator)),
            mass=random_generator.uniform(lightest, heaviest),
            friction=random_generator.uniform(lowest_friction, highest_friction),
            offset_x=random_generator.uniform(-largest_offset, largest_offset),
            offset_y=random_generator.uniform(-largest_offset, largest_offset),
        )

    @property
    def ripeness(self) -> Ripeness:
        """
        How far the avocado has ripened.
        """
        position = float(
            avocado_physics.ripeness(
                firmness=self.firmness, boundary_firmness=self.boundary_firmness
            )
        )
        return Ripeness(value=Ripeness.closed_range(lower=position, upper=position))

    def press_depth(self, *, force: float) -> float:
        """
        :param force: The force pressing the avocado, in newtons.
        :return: How deep the force presses the avocado in, in meters, at most as deep as
            the standard press.
        """
        return min(
            self.standard_press_depth * force / self.firmness,
            self.standard_press_depth,
        )

    def apply_to(self, *, simulation: MujocoSim, avocado: SimulatedAvocado) -> None:
        """
        Put the avocado into these conditions, as if the simulation had been built with
        them.

        :param simulation: The simulation the avocado lies in.
        :param avocado: The avocado of the simulation.
        """
        model = simulation.simulator._mj_model
        body = avocado.body_index
        geoms = avocado.geom_indices
        model.body_mass[body] = self.mass
        model.body_inertia[body] = (
            avocado.modelled_inertia * self.mass / avocado.modelled_mass
        )
        mujoco.mj_setConst(model, mujoco.MjData(model))
        model.geom_priority[geoms] = 1
        model.geom_solref[geoms] = avocado_physics.contact_solref(
            mass=self.mass, firmness=self.firmness, timestep=model.opt.timestep
        )
        model.geom_solimp[geoms] = avocado_physics.contact_solimp()
        model.geom_friction[geoms, 0] = self.friction
        connection = avocado.avocado.root.parent_connection
        connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=self.offset_x,
                y=self.offset_y,
                reference_frame=simulation.world.root,
            )
            @ connection.origin
        )
        avocado.avocado.ripeness = self.ripeness
