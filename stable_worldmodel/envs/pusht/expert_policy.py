"""Deprecated: import ``PushTWeakPolicy`` from
``stable_worldmodel.policy``."""

import warnings

from stable_worldmodel.policy.experts.pusht import (
    PushTWeakPolicy as WeakPolicy,
)

warnings.warn(
    'stable_worldmodel.envs.pusht.expert_policy is deprecated; import '
    'PushTWeakPolicy from stable_worldmodel.policy',
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ['WeakPolicy']
