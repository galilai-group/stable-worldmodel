"""Deprecated: make ``swm/CartPoleControl-v1`` with ``gym.make``."""

from stable_worldmodel.envs.gymnasium_control import _warn, _wrapper

_warn(__name__)

CartPoleWrapper = _wrapper('swm/CartPoleControl-v1', 'CartPoleWrapper')

__all__ = ['CartPoleWrapper']
