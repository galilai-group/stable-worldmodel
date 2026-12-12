"""The DM Control env classes, with the arguments of the SWM classes.

``gym.make``, such as ``gym.make('swm/WalkerDMControl-v0')``, makes the
same env.
"""

from stable_worldmodel.envs import lazy_exports

_PARAMS = ('seed', 'environment_kwargs', 'render_mode')
"""Positional arguments of the old wrapper classes."""

_TASK_PARAMS = ('task', *_PARAMS)
"""Positional arguments of the old wrapper classes that take a task."""


__getattr__ = lazy_exports(__name__, {'ExpertPolicy': 'expert_policy'})

__all__ = ['ExpertPolicy']
