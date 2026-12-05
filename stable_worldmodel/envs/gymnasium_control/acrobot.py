"""Deprecated: make ``swm/AcrobotControl-v1`` with ``gym.make``."""

from stable_worldmodel.envs.gymnasium_control import _PARAMS, _deprecated
from stable_worldmodel.envs.snv import deprecated_env

_deprecated(__name__)

AcrobotWrapper = deprecated_env(
    'swm/AcrobotControl-v1', 'AcrobotWrapper', _PARAMS
)

__all__ = ['AcrobotWrapper']
