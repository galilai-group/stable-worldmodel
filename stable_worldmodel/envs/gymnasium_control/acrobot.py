"""Deprecated: make ``swm/AcrobotControl-v1`` with ``gym.make``."""

from stable_worldmodel.envs.gymnasium_control import _PARAMS, _USE
from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, _USE)

AcrobotWrapper = deprecated_env(
    'swm/AcrobotControl-v1', 'AcrobotWrapper', _PARAMS
)

__all__ = ['AcrobotWrapper']
