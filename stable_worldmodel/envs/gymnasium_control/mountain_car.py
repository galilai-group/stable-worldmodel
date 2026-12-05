"""Deprecated: make ``swm/MountainCarControl-v0`` and
``swm/MountainCarContinuousControl-v0`` with ``gym.make``."""

from stable_worldmodel.envs.gymnasium_control import _warn, _wrapper

_warn(__name__)

MountainCarWrapper = _wrapper(
    'swm/MountainCarControl-v0', 'MountainCarWrapper'
)
MountainCarContinuousWrapper = _wrapper(
    'swm/MountainCarContinuousControl-v0', 'MountainCarContinuousWrapper'
)

__all__ = ['MountainCarContinuousWrapper', 'MountainCarWrapper']
