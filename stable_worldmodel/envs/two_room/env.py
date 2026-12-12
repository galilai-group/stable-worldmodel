"""``TwoRoomEnv``: the ``swm/TwoRoom-v1`` env, with the arguments of the SWM
class."""

from stable_worldmodel.envs.snv import env_class
from stable_worldmodel.envs.two_room import _PARAMS

TwoRoomEnv = env_class('swm/TwoRoom-v1', 'TwoRoomEnv', _PARAMS)

__all__ = ['TwoRoomEnv']
