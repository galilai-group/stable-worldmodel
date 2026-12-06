"""Deprecated: import ``PushTWeakPolicy`` from ``stable_worldmodel.policy``."""

from stable_worldmodel.envs.snv.env import deprecated_module
from stable_worldmodel.policy.experts.pusht import (
    PushTWeakPolicy as WeakPolicy,
)

deprecated_module(
    'stable_worldmodel.envs.pusht.expert_policy',
    'import PushTWeakPolicy from stable_worldmodel.policy',
)

__all__ = ['WeakPolicy']
