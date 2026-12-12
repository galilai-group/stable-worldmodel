"""The ``swm/HopperDMControl-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.dmcontrol import _TASK_PARAMS
from stable_worldmodel.envs.snv import env_class

HopperDMControlWrapper = env_class(
    'swm/HopperDMControl-v0', 'HopperDMControlWrapper', _TASK_PARAMS
)

__all__ = ['HopperDMControlWrapper']
