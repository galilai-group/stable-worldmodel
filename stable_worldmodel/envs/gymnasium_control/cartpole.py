"""Deprecated: make ``swm/CartPoleControl-v1`` with ``gym.make``."""

from stable_worldmodel.envs.gymnasium_control import _PARAMS, _USE
from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, _USE)

CartPoleWrapper = deprecated_env(
    'swm/CartPoleControl-v1', 'CartPoleWrapper', _PARAMS
)

__all__ = ['CartPoleWrapper']
