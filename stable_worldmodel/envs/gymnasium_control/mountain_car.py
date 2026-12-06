"""Deprecated: make ``swm/MountainCarControl-v0`` and
``swm/MountainCarContinuousControl-v0`` with ``gym.make``."""

from stable_worldmodel.envs.gymnasium_control import _PARAMS, _USE
from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, _USE)

MountainCarWrapper = deprecated_env(
    'swm/MountainCarControl-v0', 'MountainCarWrapper', _PARAMS
)
MountainCarContinuousWrapper = deprecated_env(
    'swm/MountainCarContinuousControl-v0',
    'MountainCarContinuousWrapper',
    _PARAMS,
)

__all__ = ['MountainCarContinuousWrapper', 'MountainCarWrapper']
