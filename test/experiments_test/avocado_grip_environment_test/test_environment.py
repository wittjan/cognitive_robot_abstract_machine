"""
Tests for the Gymnasium environment in which Tracy's left hand grips and lifts an
avocado.
"""

from __future__ import annotations

from collections.abc import Iterator

import gymnasium
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from experiments.avocado_grip_environment.conditions import AvocadoConditions
from experiments.avocado_grip_environment.environment import (
    AvocadoGripEnvironment,
    InfoKey,
    ResetOption,
)
from semantic_digital_twin.semantic_annotations.qualities.quality import RipenessStage

from ..avocado_handover_demo_test.test_demo import runs_the_physics

# %% the environment


@pytest.fixture(scope="module")
def environment() -> Iterator[AvocadoGripEnvironment]:
    """
    The environment all the tests share, since building it takes ten seconds.
    """
    environment = AvocadoGripEnvironment()
    yield environment
    environment.close()


def run_episode(
    *, environment: AvocadoGripEnvironment, grip_shares: list[float], **reset_arguments
) -> tuple[np.ndarray, dict[str, float | bool]]:
    """
    :param grip_shares: The action of every step of the episode.
    :param reset_arguments: What the episode is reset with.
    :return: Every observation and reward of the episode, and the info of its last step.
    """
    environment.reset(**reset_arguments)
    results = []
    for grip_share in grip_shares:
        observation, reward, terminated, _, info = environment.step(
            np.array([grip_share], dtype=np.float32)
        )
        results.append(np.append(observation, reward))
        if terminated:
            break
    return np.array(results), info


@runs_the_physics
def test_the_environment_follows_the_gymnasium_interface(
    environment: AvocadoGripEnvironment,
):
    check_env(environment)


@runs_the_physics
def test_the_same_seed_and_actions_repeat_exactly_after_another_episode(
    environment: AvocadoGripEnvironment,
):
    grip_shares = [0.1 if (step // 20) % 2 else 0.5 for step in range(60)]

    first, _ = run_episode(environment=environment, grip_shares=grip_shares, seed=7)
    run_episode(environment=environment, grip_shares=[1.0] * 30, seed=8)
    second, _ = run_episode(environment=environment, grip_shares=grip_shares, seed=7)

    assert np.array_equal(first, second)


def avocado_height(*, environment: AvocadoGripEnvironment) -> float:
    """
    :return: How high above the world's origin the avocado's base is, in meters.
    """
    return float(environment.avocado.avocado.root.global_transform.to_np()[2, 3])


@runs_the_physics
def test_a_full_grip_lifts_the_avocado_and_no_grip_drops_it(
    environment: AvocadoGripEnvironment,
):
    options = {
        ResetOption.CONDITIONS: AvocadoConditions(
            firmness=20.0, mass=0.25, friction=0.6
        )
    }

    _, gripped = run_episode(
        environment=environment, grip_shares=[1.0] * 300, options=options
    )
    lifted_height = avocado_height(environment=environment)
    _, released = run_episode(
        environment=environment, grip_shares=[0.0] * 300, options=options
    )
    dropped_height = avocado_height(environment=environment)

    assert gripped[InfoKey.IS_SUCCESS]
    assert lifted_height - dropped_height == pytest.approx(
        environment.lift_height, abs=0.01
    )
    assert not released[InfoKey.IS_SUCCESS]


@runs_the_physics
def test_lifting_a_soft_avocado_gently_earns_more_than_leaving_it(
    environment: AvocadoGripEnvironment,
):
    options = {
        ResetOption.CONDITIONS: AvocadoConditions(firmness=8.0, mass=0.25, friction=0.6)
    }

    lifted, left = (
        run_episode(
            environment=environment, grip_shares=[grip_share] * 300, options=options
        )[0][:, -1].sum()
        for grip_share in (0.05, 0.0)
    )

    assert lifted > left


# %% the conditions


def test_the_same_force_presses_a_riper_avocado_in_deeper():
    force = 5.0
    firm, soft = (
        AvocadoConditions(firmness=firmness, mass=0.25, friction=0.6)
        for firmness in (40.0, 10.0)
    )

    assert firm.press_depth(force=force) == (
        AvocadoConditions.standard_press_depth * force / firm.firmness
    )
    assert soft.press_depth(force=force) > firm.press_depth(force=force)


@pytest.mark.parametrize(
    ("firmness", "stage"),
    [
        (200.0, RipenessStage.UNRIPE),
        (40.0, RipenessStage.RIPE),
        (10.0, RipenessStage.OVERRIPE),
    ],
)
def test_the_firmness_of_an_avocado_sets_its_ripeness_stage(
    firmness: float, stage: RipenessStage
):
    conditions = AvocadoConditions(firmness=firmness, mass=0.25, friction=0.6)

    assert conditions.ripeness.stage == stage


# %% parallel scenes


@runs_the_physics
def test_parallel_environments_hold_different_avocados_and_step_together():
    environments = gymnasium.make_vec(
        "AvocadoGrip-v0",
        num_envs=2,
        vectorization_mode="async",
        vector_kwargs={"context": "spawn"},
    )

    observations, reset_info = environments.reset(seed=[1, 2])
    stepped, rewards, _, _, step_info = environments.step(
        np.full((2, 1), 0.5, dtype=np.float32)
    )
    environments.close()

    assert reset_info[InfoKey.FIRMNESS][0] != reset_info[InfoKey.FIRMNESS][1]
    assert reset_info[InfoKey.MASS][0] != reset_info[InfoKey.MASS][1]
    assert stepped.shape == observations.shape
    assert rewards.shape == (2,)
    assert (step_info[InfoKey.FIRMNESS] == reset_info[InfoKey.FIRMNESS]).all()
