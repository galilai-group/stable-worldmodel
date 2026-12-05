"""Deprecated: import ``PiecewiseExpert`` from ``stable_worldmodel.policy``."""

import warnings

from stable_worldmodel.policy.experts.piecewise import (
    PiecewiseExpert as ExpertPolicy,
)

warnings.warn(
    'stable_worldmodel.envs.piecewise.expert_policy is deprecated; import '
    'PiecewiseExpert from stable_worldmodel.policy',
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ['ExpertPolicy']
