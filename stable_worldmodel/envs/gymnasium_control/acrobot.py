"""The ``swm/AcrobotControl-v1`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.gymnasium_control import _PARAMS
from stable_worldmodel.envs.snv import env_class

AcrobotWrapper = env_class('swm/AcrobotControl-v1', 'AcrobotWrapper', _PARAMS)

__all__ = ['AcrobotWrapper']
