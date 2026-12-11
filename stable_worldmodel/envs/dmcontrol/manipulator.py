"""Deprecated: make ``swm/ManipulatorDMControl-v0`` with ``gym.make``."""

from stable_worldmodel.envs.dmcontrol import _PARAMS, _USE
from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, _USE)

ManipulatorDMControlWrapper = deprecated_env(
    'swm/ManipulatorDMControl-v0', 'ManipulatorDMControlWrapper', _PARAMS
)

__all__ = ['ManipulatorDMControlWrapper']
