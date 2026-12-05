"""Deprecated: make PushT with ``gym.make('swm/PushT-v1')``.

``swm/PushT-v1`` runs on stable-envs. ``PushT`` makes the same env as
``gym.make`` for one release and takes the arguments of the old class.
"""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.pusht.env',
    "make the env with gym.make('swm/PushT-v1')",
)

PushT = deprecated_env(
    'swm/PushT-v1',
    'PushT',
    (
        'block_cog',
        'damping',
        'render_action',
        'resolution',
        'with_target',
        'render_mode',
        'relative',
        'init_value',
    ),
)

__all__ = ['PushT']
