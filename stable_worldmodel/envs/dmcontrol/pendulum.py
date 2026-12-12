"""The ``swm/PendulumDMControl-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.dmcontrol import _PARAMS
from stable_worldmodel.envs.snv import env_class

PendulumDMControlWrapper = env_class(
    'swm/PendulumDMControl-v0', 'PendulumDMControlWrapper', _PARAMS
)

__all__ = ['PendulumDMControlWrapper']
