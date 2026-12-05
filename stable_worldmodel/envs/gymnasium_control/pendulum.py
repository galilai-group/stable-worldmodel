"""Deprecated: make ``swm/PendulumControl-v1`` with ``gym.make``."""

from stable_worldmodel.envs.gymnasium_control import _PARAMS, _deprecated
from stable_worldmodel.envs.snv import deprecated_env

_deprecated(__name__)

PendulumWrapper = deprecated_env(
    'swm/PendulumControl-v1', 'PendulumWrapper', _PARAMS
)

__all__ = ['PendulumWrapper']
