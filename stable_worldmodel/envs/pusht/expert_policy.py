"""Deprecated: import ``PushTWeakPolicy`` from ``stable_worldmodel.policy``."""

from stable_worldmodel.envs.snv import deprecated_module
from stable_worldmodel.policy.experts.pusht import (
    PushTWeakPolicy as WeakPolicy,
)

deprecated_module(
    __name__, 'import PushTWeakPolicy from stable_worldmodel.policy'
)

__all__ = ['WeakPolicy']
