"""Deprecated: make ``swm/AcrobotDMControl-v0`` with ``gym.make``."""

from stable_worldmodel.envs.dmcontrol import _PARAMS, _USE
from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, _USE)

AcrobotDMControlWrapper = deprecated_env(
    'swm/AcrobotDMControl-v0', 'AcrobotDMControlWrapper', _PARAMS
)

__all__ = ['AcrobotDMControlWrapper']
