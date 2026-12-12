"""The ``swm/PushT-Discrete-v1`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.snv import env_class

PushTDiscrete = env_class(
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
