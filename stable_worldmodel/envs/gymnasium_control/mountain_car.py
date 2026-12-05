"""Deprecated: make ``swm/MountainCarControl-v0`` and
``swm/MountainCarContinuousControl-v0`` with ``gym.make``."""

from stable_worldmodel.envs.gymnasium_control import _PARAMS, _deprecated
from stable_worldmodel.envs.snv import deprecated_env

_deprecated(__name__)

MountainCarWrapper = deprecated_env(
    'swm/MountainCarControl-v0', 'MountainCarWrapper', _PARAMS
)
MountainCarContinuousWrapper = deprecated_env(
    'swm/MountainCarContinuousControl-v0',
    'MountainCarContinuousWrapper',
    _PARAMS,
)

__all__ = ['MountainCarContinuousWrapper', 'MountainCarWrapper']
