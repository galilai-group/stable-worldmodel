"""Deprecated: import ``PiecewiseExpert`` from ``stable_worldmodel.policy``."""

from stable_worldmodel.envs.snv.env import deprecated_module
from stable_worldmodel.policy.experts.piecewise import (
    PiecewiseExpert as ExpertPolicy,
)

deprecated_module(
    'stable_worldmodel.envs.piecewise.expert_policy',
    'import PiecewiseExpert from stable_worldmodel.policy',
)

__all__ = ['ExpertPolicy']
