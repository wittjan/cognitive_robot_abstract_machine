"""
The solid avocado's physics that a MuJoCo model cannot express, in numpy alone.

How ripeness sets firmness and every property, and how hard a knife is pushed back.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

# %% ripeness


def softening(
    *, firmness: ArrayLike, hard_firmness: float, overripe_firmness: float
) -> NDArray:
    """
    :param firmness: Firmness of fruits, in newtons.
    :param hard_firmness: Firmness of a fruit just picked, in newtons.
    :param overripe_firmness: Firmness of a fruit past eating, in newtons.
    :return: How far each fruit has softened, from 0 at the hard firmness to 1 at the
        overripe one, log-linearly and clipped to that range.
    """
    share = np.log(hard_firmness / np.asarray(firmness, dtype=float)) / np.log(
        hard_firmness / overripe_firmness
    )
    return np.clip(share, 0.0, 1.0)


def property_value(
    *, when_hard: float, when_overripe: float, softening: ArrayLike
) -> NDArray:
    """
    :param when_hard: The property's value in a hard fruit.
    :param when_overripe: Its value in an overripe fruit.
    :param softening: How far fruits have softened, from 0 to 1.
    :return: The property's value in each fruit, log-linearly between the two ends.
    """
    share = np.asarray(softening, dtype=float)
    return np.exp((1 - share) * np.log(when_hard) + share * np.log(when_overripe))


def firmness(*, ripeness: ArrayLike, boundary_firmness: dict[float, float]) -> NDArray:
    """
    :param ripeness: How far fruits have ripened, on the scale from 0 to 1.
    :param boundary_firmness: The firmness at the start of ripening, where each later
        stage begins and at the end of ripening, by those positions on the ripeness
        scale from 0 to 1.
    :return: How firm each fruit is, in newtons, log-linearly between the boundaries.
    """
    positions = sorted(boundary_firmness)
    return np.exp(
        np.interp(
            np.asarray(ripeness, dtype=float),
            positions,
            [np.log(boundary_firmness[position]) for position in positions],
        )
    )


# %% knife


def fading(*, speed: ArrayLike, resting_speed: float = 0.001) -> NDArray:
    """
    :param speed: How fast a tool moves into the material, in metres per second.
    :param resting_speed: Speed below which the material's resistance fades out.
    :return: The share of its full strength the material resists with: like dry
        friction, all of it while the tool moves, less as it comes to rest.
    """
    return np.tanh(np.maximum(np.asarray(speed, dtype=float), 0.0) / resting_speed)


def cutting_force(
    *,
    edge_in_skin: ArrayLike,
    edge_in_flesh: ArrayLike,
    push_speed: ArrayLike,
    draw_speed: ArrayLike,
    skin_cutting_resistance: ArrayLike,
    flesh_cutting_resistance: ArrayLike,
    slicing_relief: float = 0.4,
    resting_speed: float = 0.001,
) -> NDArray:
    """
    :param edge_in_skin: Length of cutting edge in the skin, in metres.
    :param edge_in_flesh: Length of cutting edge in the flesh, in metres.
    :param push_speed: Speed of the blade along its cutting direction through the
        piece, in metres per second.
    :param draw_speed: Speed of the blade along its edge, in metres per second.
    :param skin_cutting_resistance: Force per length of edge in skin, in newtons per
        metre.
    :param flesh_cutting_resistance: Force per length of edge in flesh, in newtons per
        metre.
    :param slicing_relief: Largest share of the resistance drawing the blade saves.
    :param resting_speed: As for :func:`fading`.
    :return: The force in newtons against the blade's cutting direction; none while the
        blade does not push. A simulation caps it at the force that stops tool and
        piece within one step.
    """
    push_speed = np.asarray(push_speed, dtype=float)
    draw_speed = np.abs(np.asarray(draw_speed, dtype=float))
    pushing = push_speed > 0.0
    drawn_share = np.divide(
        draw_speed,
        draw_speed + push_speed,
        out=np.zeros_like(draw_speed + push_speed),
        where=pushing,
    )
    strength = fading(speed=push_speed, resting_speed=resting_speed) * (
        1.0 - slicing_relief * drawn_share
    )
    held_back = np.asarray(skin_cutting_resistance) * np.asarray(
        edge_in_skin
    ) + np.asarray(flesh_cutting_resistance) * np.asarray(edge_in_flesh)
    return np.where(pushing, strength * held_back, 0.0)
