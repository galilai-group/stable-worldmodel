"""The ``swm/PendulumControl-v1`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.gymnasium_control import _PARAMS
from stable_worldmodel.envs.snv import env_class

PendulumWrapper = env_class(
    'swm/PendulumControl-v1', 'PendulumWrapper', _PARAMS
)

__all__ = ['PendulumWrapper']
