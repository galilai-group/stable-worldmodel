"""Deprecated: make PushT-Discrete with ``gym.make('swm/PushT-Discrete-v1')``.

``swm/PushT-Discrete-v1`` runs on stable-envs. ``PushTDiscrete`` makes
the same env as ``gym.make`` for one release.
"""

import warnings

from stable_worldmodel.envs.snv.env import SnvEnv

warnings.warn(
    'stable_worldmodel.envs.pusht.env_discrete is deprecated; make the env '
    "with gym.make('swm/PushT-Discrete-v1')",
    DeprecationWarning,
    stacklevel=2,
)


class PushTDiscrete(SnvEnv):
    """``gym.make('swm/PushT-Discrete-v1', **kwargs)``, without the
    Gymnasium wrappers."""

    def __init__(self, render_mode='rgb_array', **kwargs):
        super().__init__(
            'swm/PushT-Discrete-v1', render_mode=render_mode, **kwargs
        )


__all__ = ['PushTDiscrete']
