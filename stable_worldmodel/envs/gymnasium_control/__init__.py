"""Deprecated: the classic-control ids run on stable-envs.

Make them with ``gym.make``, such as ``gym.make('swm/CartPoleControl-v1')``.
The names of this package make the same env for one more release.
"""

_MODULES = {
    'GymControlWrapper': 'base',
    'CartPoleWrapper': 'cartpole',
    'MountainCarWrapper': 'mountain_car',
    'MountainCarContinuousWrapper': 'mountain_car',
    'AcrobotWrapper': 'acrobot',
    'PendulumWrapper': 'pendulum',
}


_PARAMS = ('env_id', 'render_mode')
"""Positional arguments of the old wrapper classes."""


def _deprecated(module: str) -> None:
    from stable_worldmodel.envs.snv import deprecated_module

    deprecated_module(
        module,
        'make the classic-control ids with gym.make, such as '
        "gym.make('swm/CartPoleControl-v1')",
    )


def __getattr__(name):
    if name in _MODULES:
        import importlib

        module = importlib.import_module(f'{__name__}.{_MODULES[name]}')
        return getattr(module, name)
    raise AttributeError(name)


__all__ = list(_MODULES)
