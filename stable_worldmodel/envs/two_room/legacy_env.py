"""Deprecated: make ``swm/TwoRoom-v1`` with ``gym.make``."""

from stable_worldmodel.envs.snv import (
    deprecated_env,
    deprecated_module,
    frame_shape,
)
from stable_worldmodel.envs.two_room import _PARAMS, _USE

deprecated_module(__name__, _USE)


class TwoRoomEnv(deprecated_env('swm/TwoRoom-v1', 'TwoRoomEnv', _PARAMS)):
    """Deprecated: the ``gym.make('swm/TwoRoom-v1')`` env; ``render_size``
    sets the size of the ``render()`` frames."""

    def __init__(self, render_size: int = 224, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pool.frame_shape = frame_shape(render_size)


__all__ = ['TwoRoomEnv']
