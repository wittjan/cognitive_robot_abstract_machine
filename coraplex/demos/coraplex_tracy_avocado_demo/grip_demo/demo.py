"""
Several Tracys grip an avocado each at the same time, side by side in one MuJoCo viewer.

Run it from inside this folder, until the viewer is closed, with::

    python demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# The demos share the modules of the folder above.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import logging
import math
import time
from contextlib import closing
from dataclasses import dataclass, field
from functools import partial

import gymnasium
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium.vector import AsyncVectorEnv

from grip_demo.environment import InfoKey

logger = logging.getLogger(__name__)

# %% the window


@dataclass(kw_only=True)
class SceneGrid:
    """
    Draws simulations of the same model side by side in one MuJoCo viewer.
    """

    viewer: mujoco.viewer.Handle
    """
    The viewer, opened with :attr:`model` and :attr:`first_scene`.
    """

    model: mujoco.MjModel
    """
    The model all the scenes share.
    """

    first_scene: mujoco.MjData
    """
    The state of the first scene, which the viewer draws itself.
    """

    scene_count: int
    """
    How many scenes there are.
    """

    spacing: float = 2.0
    """
    How far apart neighbouring scenes are drawn, in meters.
    """

    label_height: float = 1.6
    """
    How high above the floor the label of a scene floats, in meters.
    """

    def __post_init__(self) -> None:
        """
        Let the camera look at the middle of the scenes from the front.
        """
        offsets = [self.offset(scene=scene) for scene in range(self.scene_count)]
        with self.viewer.lock():
            self.viewer.cam.lookat[:] = self.model.stat.center + np.mean(
                offsets, axis=0
            )
            self.viewer.cam.distance = self.spacing * (1 + self.columns)
            self.viewer.cam.azimuth = 200
            self.viewer.cam.elevation = -30

    @property
    def columns(self) -> int:
        """
        How many scenes stand next to each other.
        """
        return math.ceil(math.sqrt(self.scene_count))

    def offset(self, *, scene: int) -> np.ndarray:
        """
        :param scene: The number of a scene.
        :return: How far from the first scene it is drawn, in meters.
        """
        row, column = divmod(scene, self.columns)
        return self.spacing * np.array([row, column, 0.0])

    def show(
        self, *, joint_positions: tuple[np.ndarray, ...], labels: list[str]
    ) -> None:
        """
        :param joint_positions: The joint positions of every scene.
        :param labels: What to write above every scene.
        """
        drawing = self.viewer.user_scn
        state = mujoco.MjData(self.model)
        with self.viewer.lock():
            drawing.ngeom = 0
            self.first_scene.qpos[:] = joint_positions[0]
            mujoco.mj_forward(self.model, self.first_scene)
            for scene in range(1, self.scene_count):
                state.qpos[:] = joint_positions[scene]
                mujoco.mj_forward(self.model, state)
                first_geom = drawing.ngeom
                mujoco.mjv_addGeoms(
                    self.model,
                    state,
                    self.viewer.opt,
                    self.viewer.perturb,
                    mujoco.mjtCatBit.mjCAT_ALL,
                    drawing,
                )
                for geom in drawing.geoms[first_geom : drawing.ngeom]:
                    geom.pos[:] += self.offset(scene=scene)
            for scene, label in enumerate(labels):
                self.add_label(scene=scene, label=label)
        self.viewer.sync()

    def add_label(self, *, scene: int, label: str) -> None:
        """
        Write a label above a scene.
        """
        drawing = self.viewer.user_scn
        position = self.model.stat.center + self.offset(scene=scene)
        position[2] = self.label_height
        geom = drawing.geoms[drawing.ngeom]
        mujoco.mjv_initGeom(
            geom,
            type=mujoco.mjtGeom.mjGEOM_LABEL,
            size=np.zeros(3),
            pos=position,
            mat=np.eye(3).flatten(),
            rgba=np.ones(4, dtype=np.float32),
        )
        geom.label = label
        drawing.ngeom += 1


# %% the demonstration


@dataclass(kw_only=True)
class AvocadoGripDemonstration:
    """
    Every scene is simulated in a process of its own and always squeezes with the same
    share of the servo's full torque, so the scenes show how the grip decides between
    dropping, lifting and squashing the avocado.
    """

    grip_shares: list[float] = field(default_factory=lambda: [0.03, 0.05, 0.1, 1.0])
    """
    The share of the servo's full torque each scene squeezes with, one scene per share.
    """

    seed: int = 0
    """
    Seeds the avocados of the scenes.
    """

    steps_per_image: int = 2
    """
    How many steps the scenes take between two updates of the viewer.
    """

    def run(self) -> None:
        """
        Run one episode after another in every scene, no faster than in real time, until
        the viewer is closed.
        """
        scene_count = len(self.grip_shares)
        actions = np.array(self.grip_shares, dtype=np.float32)[:, np.newaxis]
        make_scene = partial(gymnasium.make, "grip_demo.environment:AvocadoGrip-v0")
        with closing(
            AsyncVectorEnv([make_scene] * scene_count, context="spawn")
        ) as scenes:
            scenes.reset(seed=self.seed)
            model = scenes.get_attr("mujoco_model")[0]
            first_scene = mujoco.MjData(model)
            image_duration = self.steps_per_image / scenes.metadata["render_fps"]
            with mujoco.viewer.launch_passive(model, first_scene) as viewer:
                grid = SceneGrid(
                    viewer=viewer,
                    model=model,
                    first_scene=first_scene,
                    scene_count=scene_count,
                )
                while viewer.is_running():
                    image_start = time.perf_counter()
                    for _ in range(self.steps_per_image):
                        _, _, terminated, truncated, infos = scenes.step(actions)
                        for scene in np.flatnonzero(terminated | truncated):
                            logger.info(self.describe(scene=int(scene), infos=infos))
                    grid.show(
                        joint_positions=scenes.get_attr("joint_positions"),
                        labels=[
                            self.describe(scene=scene, infos=infos)
                            for scene in range(scene_count)
                        ],
                    )
                    elapsed = time.perf_counter() - image_start
                    time.sleep(max(0.0, image_duration - elapsed))

    def describe(self, *, scene: int, infos: dict[str, np.ndarray]) -> str:
        """
        :param scene: The number of a scene.
        :param infos: What the scenes reported with their last step.
        :return: How hard the scene grips and how its avocado fares.
        """
        return (
            f"grip {self.grip_shares[scene]:.0%}: "
            f"pressed in {1000 * infos[InfoKey.PRESS_DEPTH][scene]:.1f} mm"
            f"{', lifted' if infos[InfoKey.IS_SUCCESS][scene] else ''}"
        )


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.INFO)
    AvocadoGripDemonstration().run()
