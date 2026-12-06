"""Deprecated: make ``swm/PendulumControl-v1`` with ``gym.make``."""

from stable_worldmodel.envs.gymnasium_control import _PARAMS, _USE
from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, _USE)

PendulumWrapper = deprecated_env(
    'swm/PendulumControl-v1', 'PendulumWrapper', _PARAMS
)

__all__ = ['PendulumWrapper']
