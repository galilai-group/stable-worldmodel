"""Deprecated: import ``PiecewiseExpert`` from ``stable_worldmodel.policy``."""

from stable_worldmodel.envs.snv import deprecated_module
from stable_worldmodel.policy.experts.piecewise import (
    PiecewiseExpert as ExpertPolicy,
)

deprecated_module(
    __name__, 'import PiecewiseExpert from stable_worldmodel.policy'
)

__all__ = ['ExpertPolicy']
