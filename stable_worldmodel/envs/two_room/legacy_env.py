"""``TwoRoomEnv``: the ``swm/TwoRoom-v1`` env, with the arguments of the SWM
class in this module."""

from stable_worldmodel.envs.snv import env_class, frame_shape
from stable_worldmodel.envs.two_room import _PARAMS


class TwoRoomEnv(env_class('swm/TwoRoom-v1', 'TwoRoomEnv', _PARAMS)):
    """The ``gym.make('swm/TwoRoom-v1')`` env; ``render_size`` sets the
    size of the ``render()`` frames."""

    def __init__(self, render_size: int = 224, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pool.frame_shape = frame_shape(render_size)


__all__ = ['TwoRoomEnv']
