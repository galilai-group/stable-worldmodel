"""Deprecated: make ``swm/PendulumDMControl-v0`` with ``gym.make``."""

from stable_worldmodel.envs.dmcontrol import _PARAMS, _USE
from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, _USE)

PendulumDMControlWrapper = deprecated_env(
    'swm/PendulumDMControl-v0', 'PendulumDMControlWrapper', _PARAMS
)

__all__ = ['PendulumDMControlWrapper']
