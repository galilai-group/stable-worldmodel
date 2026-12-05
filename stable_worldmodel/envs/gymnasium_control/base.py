"""Deprecated: the classic-control ids run on ``SnvEnv``."""

from stable_worldmodel.envs.gymnasium_control import _deprecated
from stable_worldmodel.envs.snv import SnvEnv as GymControlWrapper

_deprecated(__name__)

__all__ = ['GymControlWrapper']
