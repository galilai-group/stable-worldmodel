"""Deprecated: the classic-control ids run on ``SnvEnv``."""

from stable_worldmodel.envs.gymnasium_control import _warn
from stable_worldmodel.envs.snv import SnvEnv as GymControlWrapper

_warn(__name__)

__all__ = ['GymControlWrapper']
