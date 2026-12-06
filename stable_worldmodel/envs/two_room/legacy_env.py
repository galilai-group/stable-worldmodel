"""Deprecated: make TwoRoom with ``gym.make('swm/TwoRoom-v1')``.

``TwoRoomEnv`` makes the ``swm/TwoRoom-v1`` env on stable-envs for one
release and takes the arguments of the old class of this module.
``render_size`` sets the size of the frames of ``render()``.
"""

from stable_worldmodel.envs.snv.core import frame_shape
from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.two_room.legacy_env',
    "make the env with gym.make('swm/TwoRoom-v1')",
)

_TwoRoom = deprecated_env(
    'swm/TwoRoom-v1',
    'TwoRoomEnv',
    ('render_mode', 'render_target', 'init_value'),
)


class TwoRoomEnv(_TwoRoom):
    """Deprecated: the ``gym.make('swm/TwoRoom-v1')`` env, with the
    arguments of the old class of this module."""

    def __init__(self, render_size: int = 224, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pool.frame_shape = frame_shape(render_size)


__all__ = ['TwoRoomEnv']
