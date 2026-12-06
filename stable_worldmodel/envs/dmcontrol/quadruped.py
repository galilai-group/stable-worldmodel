"""Deprecated: make ``swm/QuadrupedDMControl-v0`` with ``gym.make``."""

from stable_worldmodel.envs.dmcontrol import _TASK_PARAMS, _USE
from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, _USE)

QuadrupedDMControlWrapper = deprecated_env(
    'swm/QuadrupedDMControl-v0', 'QuadrupedDMControlWrapper', _TASK_PARAMS
)

__all__ = ['QuadrupedDMControlWrapper']
