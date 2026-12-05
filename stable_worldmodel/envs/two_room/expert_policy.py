"""Deprecated: import ``TwoRoomExpert`` from ``stable_worldmodel.policy``."""

import warnings

from stable_worldmodel.policy.experts.two_room import (
    TwoRoomExpert as ExpertPolicy,
)

warnings.warn(
    'stable_worldmodel.envs.two_room.expert_policy is deprecated; import '
    'TwoRoomExpert from stable_worldmodel.policy',
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ['ExpertPolicy']
