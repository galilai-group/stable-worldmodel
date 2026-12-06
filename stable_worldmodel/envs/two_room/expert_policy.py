"""Deprecated: import ``TwoRoomExpert`` from ``stable_worldmodel.policy``."""

from stable_worldmodel.envs.snv.env import deprecated_module
from stable_worldmodel.policy.experts.two_room import (
    TwoRoomExpert as ExpertPolicy,
)

deprecated_module(
    'stable_worldmodel.envs.two_room.expert_policy',
    'import TwoRoomExpert from stable_worldmodel.policy',
)

__all__ = ['ExpertPolicy']
