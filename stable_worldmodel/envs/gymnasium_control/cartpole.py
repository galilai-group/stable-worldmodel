"""The ``swm/CartPoleControl-v1`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.gymnasium_control import _PARAMS
from stable_worldmodel.envs.snv import env_class

CartPoleWrapper = env_class(
    'swm/CartPoleControl-v1', 'CartPoleWrapper', _PARAMS
)

__all__ = ['CartPoleWrapper']
