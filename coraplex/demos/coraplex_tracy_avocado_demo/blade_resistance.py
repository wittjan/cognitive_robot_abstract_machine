"""
The force an avocado puts up against a knife going through it in a running MuJoCo
simulation.

The resistances are those of the solid avocado demonstration.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np
import trimesh

import avocado_physics
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.semantic_annotations.qualities.quality import (
    Ripeness,
    RipenessStage,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Avocado,
    CuttingKnife,
)
from semantic_digital_twin.world_description.geometry import Mesh
from semantic_digital_twin.world_description.world_entity import Body

# %% how hard a tissue is to cut


@dataclass(kw_only=True)
class CuttingResistance:
    """
    The force per length of cutting edge a blade needs to go through a tissue, over the
    ripening of the fruit.
    """

    when_hard: float
    """
    The resistance in a fruit just picked, in newtons per meter.
    """

    when_overripe: float
    """
    The resistance in a fruit at the end of ripening, in newtons per meter.
    """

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

    def value_at(self, *, ripeness: Ripeness) -> float:
        """
        :param ripeness: How far the fruit has ripened.
        :return: The resistance at the middle of the ripeness, in newtons per meter.
        """
        boundary_firmness = self.boundary_firmness
        firmness = avocado_physics.firmness(
            ripeness=(ripeness.value.lower + ripeness.value.upper) / 2,
            boundary_firmness=boundary_firmness,
        )
        softening = avocado_physics.softening(
            firmness=firmness,
            hard_firmness=boundary_firmness[Ripeness.scale.lower],
            overripe_firmness=boundary_firmness[Ripeness.scale.upper],
        )
        return float(
            avocado_physics.property_value(
                when_hard=self.when_hard,
                when_overripe=self.when_overripe,
                softening=softening,
            )
        )


# %% the blade in the avocado


@dataclass(kw_only=True)
class BladeResistance:
    """
    Pushes a knife back, and the avocado along with it, before every step of the physics
    in which the knife's edge pushes through skin or flesh.
    """

    avocado: Avocado
    """
    The avocado, whose visual shapes are its skin, its flesh and its pit, and whose
    ripeness is known.
    """

    knife: CuttingKnife
    """
    The knife, whose tool frame has its x axis along the edge and its z axis away from
    it.
    """

    simulation: MujocoSim
    """
    The physics the forces act in.
    """

    edge_depth: float
    """
    How far the edge lies below the knife's tool frame, in meters.
    """

    edge_reach: float
    """
    How far the edge reaches to both sides of the knife's tool frame, in meters.
    """

    skin_resistance: CuttingResistance = field(
        default_factory=lambda: CuttingResistance(
            when_hard=1500.0, when_overripe=1000.0
        )
    )
    """
    How hard the skin is to cut, which is an estimate.
    """

    flesh_resistance: CuttingResistance = field(
        default_factory=lambda: CuttingResistance(when_hard=1000.0, when_overripe=90.0)
    )
    """
    How hard the flesh is to cut, which is an estimate.
    """

    largest_force: float = field(init=False, default=0.0)
    """
    The largest force the knife has met so far, in newtons.
    """

    def attach(self) -> None:
        """
        Exert the force before every step of the physics from now on.
        """
        self.simulation.simulator.pre_step_callback = self.push_back

    def detach(self) -> None:
        """
        Exert no force any more.
        """
        del self.simulation.simulator.pre_step_callback
        self.simulation.simulator._mj_data.qfrc_applied[:] = 0.0

    def push_back(self) -> None:
        """
        Exert the force on the knife, and its reaction on the avocado, for the next step
        of the physics.
        """
        data = self.simulation.simulator._mj_data
        data.qfrc_applied[:] = 0.0
        skin, flesh, _ = self.avocado.root.visual
        in_skin, in_flesh = (self.edge_inside(shape=shape) for shape in (skin, flesh))
        inside = np.concatenate([in_skin, in_flesh])
        if len(inside) == 0:
            return
        tool = data.body(self.body_name(body=self.knife.get_tool_frame()))
        along_edge, _, backwards = tool.xmat.reshape(3, 3).T
        point = tool.xpos + inside.mean() * along_edge - self.edge_depth * backwards
        velocity = self.velocity(body=self.knife.root, point=point) - self.velocity(
            body=self.avocado.root, point=point
        )
        force = float(
            avocado_physics.cutting_force(
                edge_in_skin=np.ptp(in_skin, axis=1).sum(),
                edge_in_flesh=np.ptp(in_flesh, axis=1).sum(),
                push_speed=-velocity @ backwards,
                draw_speed=velocity @ along_edge,
                skin_cutting_resistance=self.skin_resistance.value_at(
                    ripeness=self.avocado.ripeness
                ),
                flesh_cutting_resistance=self.flesh_resistance.value_at(
                    ripeness=self.avocado.ripeness
                ),
            )
        )
        self.largest_force = max(self.largest_force, force)
        for body, push in (
            (self.knife.root, force * backwards),
            (self.avocado.root, -force * backwards),
        ):
            mujoco.mj_applyFT(
                self.simulation.simulator._mj_model,
                data,
                push,
                np.zeros(3),
                point,
                data.body(self.body_name(body=body)).id,
                data.qfrc_applied,
            )

    def edge_inside(self, *, shape: Mesh) -> np.ndarray:
        """
        :param shape: A part of the avocado.
        :return: Where the edge enters and leaves the part, along the x axis of the
            knife's tool frame, one row for each stretch of the edge inside.
        """
        data = self.simulation.simulator._mj_data
        tool = data.body(self.body_name(body=self.knife.get_tool_frame()))
        avocado = data.body(self.body_name(body=self.avocado.root))
        world_R_tool = tool.xmat.reshape(3, 3)
        tool_T_avocado = np.eye(4)
        tool_T_avocado[:3, :3] = world_R_tool.T @ avocado.xmat.reshape(3, 3)
        tool_T_avocado[:3, 3] = world_R_tool.T @ (avocado.xpos - tool.xpos)
        vertices = trimesh.transform_points(
            shape.mesh.vertices, tool_T_avocado @ shape.origin.to_np()
        )
        triangles = vertices[shape.mesh.faces]
        across = triangles[:, :, 1:] - np.array([0.0, -self.edge_depth])
        following, last = np.roll(across, -1, axis=1), np.roll(across, -2, axis=1)
        areas = following[..., 0] * last[..., 1] - following[..., 1] * last[..., 0]
        is_hit = np.all(areas > 0, axis=1) | np.all(areas < 0, axis=1)
        shares = areas[is_hit] / areas[is_hit].sum(axis=1, keepdims=True)
        crossings = np.sort((shares * triangles[is_hit, :, 0]).sum(axis=1))
        stretches = crossings[: len(crossings) // 2 * 2].reshape(-1, 2)
        stretches = stretches.clip(-self.edge_reach, self.edge_reach)
        return stretches[np.ptp(stretches, axis=1) > 0]

    def velocity(self, *, body: Body, point: np.ndarray) -> np.ndarray:
        """
        :param body: A body.
        :param point: A point moving with it, in the world.
        :return: How fast the point moves in the world, in meters per second.
        """
        data = self.simulation.simulator._mj_data
        simulated = data.body(self.body_name(body=body))
        turning_and_moving = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.simulation.simulator._mj_model,
            data,
            mujoco.mjtObj.mjOBJ_XBODY,
            simulated.id,
            turning_and_moving,
            0,
        )
        turning, moving = turning_and_moving[:3], turning_and_moving[3:]
        return moving + np.cross(turning, point - simulated.xpos)

    def body_name(self, *, body: Body) -> str:
        """
        :param body: A body of the world.
        :return: Its name in the physics.
        """
        return self.simulation.synchronizer.element_names.element_name(entity=body)
