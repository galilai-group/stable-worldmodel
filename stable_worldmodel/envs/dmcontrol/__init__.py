"""Deprecated: the DM Control ids run on stable-envs.

Make them with ``gym.make``, such as ``gym.make('swm/WalkerDMControl-v0')``.
The names of this package make the same env for one more release.
"""

from stable_worldmodel.envs import lazy_exports

_PARAMS = ('seed', 'environment_kwargs', 'render_mode')
"""Positional arguments of the old wrapper classes."""

_TASK_PARAMS = ('task', *_PARAMS)
"""Positional arguments of the old wrapper classes that take a task."""

_USE = (
    'make the DM Control ids with gym.make, such as '
    "gym.make('swm/WalkerDMControl-v0')"
)

__getattr__ = lazy_exports(__name__, {'ExpertPolicy': 'expert_policy'})

__all__ = ['ExpertPolicy']
