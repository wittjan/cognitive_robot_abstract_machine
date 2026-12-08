"""
A Gymnasium environment of Tracy's left hand gripping and lifting an avocado, registered
as ``AvocadoGrip-v0``.
"""

from __future__ import annotations

import gymnasium

gymnasium.register(
    id="AvocadoGrip-v0",
    entry_point="experiments.avocado_grip_environment.environment:AvocadoGripEnvironment",
    max_episode_steps=300,
)
