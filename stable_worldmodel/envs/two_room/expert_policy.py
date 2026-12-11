"""Deprecated: import ``TwoRoomExpert`` from ``stable_worldmodel.policy``."""

from stable_worldmodel.envs.snv import deprecated_module
from stable_worldmodel.policy.experts.two_room import (
    TwoRoomExpert as ExpertPolicy,
)

deprecated_module(
    __name__, 'import TwoRoomExpert from stable_worldmodel.policy'
)

__all__ = ['ExpertPolicy']
