"""Deprecated: make ``swm/CartPoleControl-v1`` with ``gym.make``."""

from stable_worldmodel.envs.gymnasium_control import _PARAMS, _deprecated
from stable_worldmodel.envs.snv import deprecated_env

_deprecated(__name__)

CartPoleWrapper = deprecated_env(
    'swm/CartPoleControl-v1', 'CartPoleWrapper', _PARAMS
)

__all__ = ['CartPoleWrapper']
