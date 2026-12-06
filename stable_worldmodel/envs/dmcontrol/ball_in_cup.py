"""Deprecated: make ``swm/BallInCupDMControl-v0`` with ``gym.make``."""

from stable_worldmodel.envs.dmcontrol import _PARAMS, _USE
from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, _USE)

BallInCupDMControlWrapper = deprecated_env(
    'swm/BallInCupDMControl-v0', 'BallInCupDMControlWrapper', _PARAMS
)

__all__ = ['BallInCupDMControlWrapper']
