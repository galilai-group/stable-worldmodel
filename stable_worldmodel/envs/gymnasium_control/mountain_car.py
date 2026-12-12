"""The ``swm/MountainCarControl-v0`` and
``swm/MountainCarContinuousControl-v0`` envs, with the arguments of the SWM
classes."""

from stable_worldmodel.envs.gymnasium_control import _PARAMS
from stable_worldmodel.envs.snv import env_class

MountainCarWrapper = env_class(
    'swm/MountainCarControl-v0', 'MountainCarWrapper', _PARAMS
)
MountainCarContinuousWrapper = env_class(
    'swm/MountainCarContinuousControl-v0',
    'MountainCarContinuousWrapper',
    _PARAMS,
)

__all__ = ['MountainCarContinuousWrapper', 'MountainCarWrapper']
