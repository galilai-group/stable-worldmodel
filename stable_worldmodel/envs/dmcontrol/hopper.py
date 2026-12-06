"""Deprecated: make ``swm/HopperDMControl-v0`` with ``gym.make``."""

from stable_worldmodel.envs.dmcontrol import _TASK_PARAMS, _USE
from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, _USE)

HopperDMControlWrapper = deprecated_env(
    'swm/HopperDMControl-v0', 'HopperDMControlWrapper', _TASK_PARAMS
)

__all__ = ['HopperDMControlWrapper']
