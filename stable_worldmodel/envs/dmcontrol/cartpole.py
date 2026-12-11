"""Deprecated: make ``swm/CartpoleDMControl-v0`` with ``gym.make``."""

from stable_worldmodel.envs.dmcontrol import _PARAMS, _USE
from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, _USE)

CartpoleDMControlWrapper = deprecated_env(
    'swm/CartpoleDMControl-v0', 'CartpoleDMControlWrapper', _PARAMS
)

__all__ = ['CartpoleDMControlWrapper']
