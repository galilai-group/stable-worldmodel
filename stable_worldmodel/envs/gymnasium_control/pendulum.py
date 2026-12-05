"""Deprecated: make ``swm/PendulumControl-v1`` with ``gym.make``."""

from stable_worldmodel.envs.gymnasium_control import _warn, _wrapper

_warn(__name__)

PendulumWrapper = _wrapper('swm/PendulumControl-v1', 'PendulumWrapper')

__all__ = ['PendulumWrapper']
