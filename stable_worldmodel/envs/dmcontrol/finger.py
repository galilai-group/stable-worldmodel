"""The ``swm/FingerDMControl-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.dmcontrol import _TASK_PARAMS
from stable_worldmodel.envs.snv import env_class

FingerDMControlWrapper = env_class(
    'swm/FingerDMControl-v0', 'FingerDMControlWrapper', _TASK_PARAMS
)

__all__ = ['FingerDMControlWrapper']
