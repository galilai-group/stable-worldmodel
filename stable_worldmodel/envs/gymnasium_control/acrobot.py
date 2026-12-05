"""Deprecated: make ``swm/AcrobotControl-v1`` with ``gym.make``."""

from stable_worldmodel.envs.gymnasium_control import _warn, _wrapper

_warn(__name__)

AcrobotWrapper = _wrapper('swm/AcrobotControl-v1', 'AcrobotWrapper')

__all__ = ['AcrobotWrapper']
