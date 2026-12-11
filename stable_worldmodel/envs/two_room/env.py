"""Deprecated: make ``swm/TwoRoom-v1`` with ``gym.make``."""

from stable_worldmodel.envs.snv import deprecated_env, deprecated_module
from stable_worldmodel.envs.two_room import _PARAMS, _USE

deprecated_module(__name__, _USE)

TwoRoomEnv = deprecated_env('swm/TwoRoom-v1', 'TwoRoomEnv', _PARAMS)

__all__ = ['TwoRoomEnv']
