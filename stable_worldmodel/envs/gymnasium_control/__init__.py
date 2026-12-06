"""Deprecated: the classic-control ids run on stable-envs.

Make them with ``gym.make``, such as ``gym.make('swm/CartPoleControl-v1')``.
The names of this package make the same env for one more release.
"""

from stable_worldmodel.envs import lazy_exports

_PARAMS = ('env_id', 'render_mode')
"""Positional arguments of the old wrapper classes."""

_USE = (
    'make the classic-control ids with gym.make, such as '
    "gym.make('swm/CartPoleControl-v1')"
)

_MODULES = {
    'GymControlWrapper': 'base',
    'CartPoleWrapper': 'cartpole',
    'MountainCarWrapper': 'mountain_car',
    'MountainCarContinuousWrapper': 'mountain_car',
    'AcrobotWrapper': 'acrobot',
    'PendulumWrapper': 'pendulum',
}

__getattr__ = lazy_exports(__name__, _MODULES)

__all__ = list(_MODULES)
