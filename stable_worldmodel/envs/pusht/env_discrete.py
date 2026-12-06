"""Deprecated: make ``swm/PushT-Discrete-v1`` with ``gym.make``."""

from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(
    __name__, "make the env with gym.make('swm/PushT-Discrete-v1')"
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
