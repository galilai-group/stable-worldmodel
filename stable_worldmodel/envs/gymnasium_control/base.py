"""Deprecated: the classic-control ids run on ``SnvEnv``."""

from stable_worldmodel.envs.gymnasium_control import _USE
from stable_worldmodel.envs.snv import SnvEnv as GymControlWrapper
from stable_worldmodel.envs.snv import deprecated_module

deprecated_module(__name__, _USE)

__all__ = ['GymControlWrapper']
