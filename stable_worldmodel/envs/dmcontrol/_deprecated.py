"""Deprecated wrapper names of the DM Control ids."""

import warnings

WRAPPERS = {
    'acrobot': ('AcrobotDMControlWrapper', 'swm/AcrobotDMControl-v0'),
    'ball_in_cup': ('BallInCupDMControlWrapper', 'swm/BallInCupDMControl-v0'),
    'cartpole': ('CartpoleDMControlWrapper', 'swm/CartpoleDMControl-v0'),
    'cheetah': ('CheetahDMControlWrapper', 'swm/CheetahDMControl-v0'),
    'finger': ('FingerDMControlWrapper', 'swm/FingerDMControl-v0'),
    'hopper': ('HopperDMControlWrapper', 'swm/HopperDMControl-v0'),
    'humanoid': ('HumanoidDMControlWrapper', 'swm/HumanoidDMControl-v0'),
    'manipulator': (
        'ManipulatorDMControlWrapper',
        'swm/ManipulatorDMControl-v0',
    ),
    'pendulum': ('PendulumDMControlWrapper', 'swm/PendulumDMControl-v0'),
    'quadruped': ('QuadrupedDMControlWrapper', 'swm/QuadrupedDMControl-v0'),
    'reacher': ('ReacherDMControlWrapper', 'swm/ReacherDMControl-v0'),
    'walker': ('WalkerDMControlWrapper', 'swm/WalkerDMControl-v0'),
}
"""Module -> (wrapper name, id)."""


def warn_module(module: str) -> None:
    """Warn that ``stable_worldmodel.envs.dmcontrol.<module>`` is
    deprecated."""
    name, env_id = WRAPPERS[module]
    warnings.warn(
        f'stable_worldmodel.envs.dmcontrol.{module} is deprecated; use '
        f'gym.make({env_id!r}) or swm.World({env_id!r}, ...)',
        DeprecationWarning,
        stacklevel=3,
    )


def wrapper(module: str):
    """The deprecated wrapper class of ``module``: a callable that takes
    the constructor arguments of the id and returns its ``gym.make`` env."""
    name, env_id = WRAPPERS[module]

    def make(**kwargs):
        from stable_worldmodel.envs.snv import SnvEnv

        warnings.warn(
            f'{name} is deprecated; use gym.make({env_id!r})',
            DeprecationWarning,
            stacklevel=2,
        )
        return SnvEnv(env_id, **kwargs)

    make.__name__ = make.__qualname__ = name
    make.__doc__ = f'Deprecated: the ``gym.make({env_id!r})`` env.'
    return make
