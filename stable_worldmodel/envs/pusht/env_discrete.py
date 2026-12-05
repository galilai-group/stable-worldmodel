"""Deprecated: make PushT-Discrete with ``gym.make('swm/PushT-Discrete-v1')``.

``swm/PushT-Discrete-v1`` runs on stable-envs. ``PushTDiscrete`` makes the
same env as ``gym.make`` for one release and takes the arguments of the old
class.
"""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.pusht.env_discrete',
    "make the env with gym.make('swm/PushT-Discrete-v1')",
)

PushTDiscrete = deprecated_env(
    'swm/PushT-Discrete-v1',
    'PushTDiscrete',
    (
        'quantizer',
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

__all__ = ['PushTDiscrete']
