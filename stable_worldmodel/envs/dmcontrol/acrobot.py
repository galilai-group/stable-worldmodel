"""The ``swm/AcrobotDMControl-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.dmcontrol import _PARAMS
from stable_worldmodel.envs.snv import env_class

AcrobotDMControlWrapper = env_class(
    'swm/AcrobotDMControl-v0', 'AcrobotDMControlWrapper', _PARAMS
)

__all__ = ['AcrobotDMControlWrapper']
