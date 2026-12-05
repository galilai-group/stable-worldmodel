"""Deprecated: the classic-control ids run on stable-envs.

Make them with ``gym.make``, such as ``gym.make('swm/CartPoleControl-v1')``.
The names of this package make the same env for one more release.
"""

import warnings

_MODULES = {
    'GymControlWrapper': 'base',
    'CartPoleWrapper': 'cartpole',
    'MountainCarWrapper': 'mountain_car',
    'MountainCarContinuousWrapper': 'mountain_car',
    'AcrobotWrapper': 'acrobot',
    'PendulumWrapper': 'pendulum',
}


def _warn(module: str) -> None:
    warnings.warn(
        f'{module} is deprecated; make the classic-control ids with '
        "gym.make, such as gym.make('swm/CartPoleControl-v1')",
        DeprecationWarning,
        stacklevel=3,
    )


def _wrapper(swm_id: str, name: str):
    """A callable with the arguments of the old wrapper class ``name``
    that makes the stable-envs env of ``swm_id``."""

    def make(env_id=None, render_mode=None, **kwargs):
        from stable_worldmodel.envs.snv import SnvEnv

        if env_id is not None:
            kwargs['env_id'] = env_id
        return SnvEnv(swm_id, render_mode=render_mode or 'rgb_array', **kwargs)

    make.__name__ = make.__qualname__ = name
    return make


def __getattr__(name):
    if name in _MODULES:
        import importlib

        module = importlib.import_module(f'{__name__}.{_MODULES[name]}')
        return getattr(module, name)
    raise AttributeError(name)


__all__ = list(_MODULES)
