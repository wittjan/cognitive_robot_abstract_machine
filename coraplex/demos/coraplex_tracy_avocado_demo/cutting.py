"""
Cutting an avocado in a running MuJoCo simulation, where a knife goes through it.

Reduced from the ``CuttableFruit`` of the solid avocado demonstration.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field

import manifold3d
import mujoco
import numpy as np
import trimesh

from blade_resistance import BladeResistance
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.node import StatechartNode, SucceedsOnObservingTrue
from scene import AvocadoDemonstration
from semantic_digital_twin.adapters.multi_sim import MujocoBuilder, MujocoSim
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Avocado,
    CuttingKnife,
)
from semantic_digital_twin.world_description.geometry import Mesh, MeshFileFormat
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

logger = logging.getLogger(__name__)

# %% a cut with the knife


@dataclass(eq=False, repr=False, kw_only=True)
class KnifeCut(SucceedsOnObservingTrue, StatechartNode, ABC):
    """
    A cut into the avocado, which resists the knife until the cut is made, and is
    changed by it then.
    """

    avocado: Avocado
    """
    The avocado, whose visual shapes are its skin, its flesh and its pit.
    """

    knife: CuttingKnife
    """
    The knife, whose tool frame has its x axis along the edge and its z axis away from
    it.
    """

    simulation: MujocoSim
    """
    The physics the avocado is cut in.
    """

    densities: list[float]
    """
    The densities of skin, flesh and pit, in kilograms per cubic meter.
    """

    edge_depth: float = 0.0175
    """
    How far the edge lies below the knife's tool frame, in meters.
    """

    edge_reach: float = 0.08
    """
    How far the edge reaches to both sides of the knife's tool frame, in meters.
    """

    resistance: BladeResistance | None = field(init=False, default=None)
    """
    The force the avocado puts up against the knife, once this started.
    """

    def on_start(self) -> None:
        """
        Lets the avocado resist the knife.
        """
        self.resistance = BladeResistance(
            avocado=self.avocado,
            knife=self.knife,
            simulation=self.simulation,
            edge_depth=self.edge_depth,
            edge_reach=self.edge_reach,
        )
        self.resistance.attach()

    def on_end(self) -> None:
        """
        Ends the resistance, and changes the avocado if the cut was made.
        """
        self.resistance.detach()
        logger.info("The knife met up to %.1f N", self.resistance.largest_force)
        if self.life_cycle_state == LifeCycleValue.SUCCEEDED:
            self.cut_avocado()

    def section(self, *, shape: Mesh) -> np.ndarray:
        """
        :param shape: A part of the avocado.
        :return: Where the edges of its mesh cross the plane of the blade, in the knife's
            tool frame, one row each.
        """
        knife_T_avocado = self.context.world.compute_forward_kinematics_np(
            root=self.knife.get_tool_frame(), tip=self.avocado.root
        )
        vertices = trimesh.transform_points(
            shape.mesh.vertices, knife_T_avocado @ shape.origin.to_np()
        )
        starts, ends = vertices[shape.mesh.edges_unique.T]
        crosses = starts[:, 1] * ends[:, 1] < 0
        starts, ends = starts[crosses], ends[crosses]
        shares = starts[:, 1] / (starts[:, 1] - ends[:, 1])
        return starts + shares[:, None] * (ends - starts)

    @abstractmethod
    def cut_avocado(self) -> None:
        """
        Changes the avocado the way the knife cut it, in the world and in the physics.
        """

    def replace_shapes(
        self, *, body: Body, visual: list[Mesh], collision: list[Mesh]
    ) -> None:
        """
        Gives a body new shapes, in the world and in the specification of the physics.

        :param body: The body.
        :param visual: The skin, flesh and pit it has, as far as it has them.
        :param collision: What it collides as, the outer shape last.
        """
        with self.context.world.modify_world():
            body.update_shapes(
                visual=ShapeCollection(shapes=visual),
                collision=ShapeCollection(shapes=collision),
            )
        self.write_to_physics(body=body)

    def update_physics(self, *, bodies: list[Body]) -> None:
        """
        Lets the physics carry on with the changed bodies, and gives them the mass they
        have there.

        :param bodies: The bodies whose shapes were replaced.
        """
        self.recompile_physics()
        with self.context.world.modify_world():
            for body in bodies:
                body.inertial = AvocadoDemonstration.modelled_inertial(
                    model=self.simulation.simulator._mj_model,
                    body_name=self.simulation.synchronizer.element_names.element_name(
                        entity=body
                    ),
                )

    @staticmethod
    def solid(*, shape: Mesh) -> manifold3d.Manifold:
        """
        :param shape: A part of the avocado.
        :return: The solid it encloses, in the avocado's frame.
        """
        mesh = shape.mesh.copy()
        mesh.merge_vertices(merge_tex=True, merge_norm=True)
        mesh.apply_transform(shape.origin.to_np())
        return manifold3d.Manifold(
            manifold3d.Mesh(
                mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32)
            )
        )

    @staticmethod
    def shape(*, solid: manifold3d.Manifold, like: Mesh) -> Mesh:
        """
        :param solid: A solid.
        :param like: The shape the solid was cut from.
        :return: The solid as a shape that looks and touches like ``like``.
        """
        surface = solid.to_mesh()
        shape = Mesh.from_trimesh(
            mesh=trimesh.Trimesh(surface.vert_properties[:, :3], surface.tri_verts),
            file_type=MeshFileFormat.STL,
        )
        shape.color = like.color
        for simulator_property in like.simulator_additional_properties:
            shape.add_simulator_property(
                simulator_property=deepcopy(simulator_property)
            )
        return shape

    def write_to_physics(self, *, body: Body) -> None:
        """
        Gives a body of the physics the shapes it has in the world, and the mass they
        have by :attr:`densities`.

        :param body: The body.
        """
        builder = MujocoBuilder(spec=self.simulation.simulator._mj_spec)
        builder.element_names = self.simulation.synchronizer.element_names
        body_specification = builder.body_spec_of(entity=body)
        for geom in body_specification.geoms:
            builder.spec.delete(geom)
        only_colliding = [shape for shape in body.collision if shape not in body.visual]
        for shape in [*body.visual, *only_colliding]:
            builder._build_shape(
                parent=body,
                shape=shape,
                is_visible=shape in body.visual,
                is_collidable=shape in body.collision,
            )
        body_specification.gravcomp = 0.0
        body_specification.explicitinertial = False
        body_specification.ipos = [np.nan] * 3
        *parts, hull = body_specification.geoms
        hull.density = 0.0
        for part, density in zip(parts, self.densities):
            part.density = density
            builder.spec.mesh(
                part.meshname
            ).inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_EXACT

    def recompile_physics(self) -> None:
        """
        Lets the physics carry on from its current state with the changed bodies.
        """
        simulator = self.simulation.simulator
        with simulator._model_lock:
            simulator._mj_model, simulator._mj_data = simulator._mj_spec.recompile(
                simulator._mj_model, simulator._mj_data
            )
            if not simulator.headless:
                simulator._renderer._sim().load(
                    simulator._mj_model, simulator._mj_data, ""
                )


# %% cutting a piece off


@dataclass(eq=False, repr=False, kw_only=True)
class CutThrough(KnifeCut):
    """
    Succeeds once the knife's edge has gone through the avocado, and then splits it
    along the plane of the blade.

    The side with the pit stays the avocado, the other side becomes a body of its own. A
    blade that meets the pit never gets through.
    """

    cut_off: Body
    """
    The freely moving body that becomes the side without the pit.

    It has no shape and no weight before, because a running statechart cannot take in
    new degrees of freedom.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        :return: Whether the edge has passed every point of the avocado in the plane of
            the blade.
        """
        skin, _, pit = self.avocado.root.visual
        section = self.section(shape=skin)
        is_through = (
            len(section) > 0
            and len(self.section(shape=pit)) == 0
            and bool(np.all(section[:, 2] > -self.edge_depth))
            and bool(np.all(np.abs(section[:, 0]) < self.edge_reach))
        )
        return ObservationStateValue.TRUE if is_through else ObservationStateValue.FALSE

    def cut_avocado(self) -> None:
        """
        Splits the avocado along the plane of the blade.
        """
        avocado = self.avocado.root
        avocado_T_knife = self.context.world.compute_forward_kinematics_np(
            root=avocado, tip=self.knife.get_tool_frame()
        )
        point, normal = avocado_T_knife[:3, 3], avocado_T_knife[:3, 1]
        pit_center = avocado.visual[-1].local_frame_bounding_box.center.to_np()[:3]
        if normal @ (pit_center - point) > 0:
            normal = -normal
        halves = [
            self.solid(shape=shape).split_by_plane(normal, normal @ point)
            for shape in avocado.visual
        ]
        self.release_cut_off()
        looks, outer_collision = list(avocado.visual), avocado.collision[-1]
        for body, solids in zip((self.cut_off, avocado), zip(*halves)):
            self.replace_shapes(
                body=body,
                visual=[
                    self.shape(solid=solid, like=look)
                    for solid, look in zip(solids, looks)
                    if not solid.is_empty()
                ],
                collision=[self.shape(solid=solids[0].hull(), like=outer_collision)],
            )
        self.cut_off.simulator_additional_properties.clear()
        self.update_physics(bodies=[self.cut_off, avocado])

    def release_cut_off(self) -> None:
        """
        Lets :attr:`cut_off` move freely from where the avocado is.
        """
        self.cut_off.parent_connection.origin = (
            self.avocado.root.global_transform.pose.to_coordinate_change()
        )
