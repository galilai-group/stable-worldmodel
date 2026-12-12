"""The ``swm/BallInCupDMControl-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.dmcontrol import _PARAMS
from stable_worldmodel.envs.snv import env_class

BallInCupDMControlWrapper = env_class(
    'swm/BallInCupDMControl-v0', 'BallInCupDMControlWrapper', _PARAMS
)

__all__ = ['BallInCupDMControlWrapper']
