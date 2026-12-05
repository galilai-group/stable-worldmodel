"""Deprecated: make TwoRoom with ``gym.make('swm/TwoRoom-v1')``.

``swm/TwoRoom-v1`` runs on stable-envs. ``TwoRoomEnv`` makes the same env
as ``gym.make`` for one release and takes the arguments of the old class.
"""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.two_room.env',
    "make the env with gym.make('swm/TwoRoom-v1')",
)

TwoRoomEnv = deprecated_env(
    'swm/TwoRoom-v1',
    'TwoRoomEnv',
    ('render_mode', 'render_target', 'init_value'),
)

__all__ = ['TwoRoomEnv']
