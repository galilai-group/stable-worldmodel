"""The ``swm/PFRocketLanding-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.snv import env_class

RocketLandingEnv = env_class(
    'swm/PFRocketLanding-v0',
    'RocketLandingEnv',
    (
        'sparse_reward',
        'ceiling',
        'max_displacement',
        'max_duration_seconds',
        'angle_representation',
        'agent_hz',
        'render_mode',
        'render_resolution',
    ),
)

__all__ = ['RocketLandingEnv']
