"""Deprecated: import ``OGBenchExpert`` from ``stable_worldmodel.policy``."""

from stable_worldmodel.envs.snv import deprecated_module
from stable_worldmodel.policy.experts.ogbench import (
    OGBenchExpert as ExpertPolicy,
)

deprecated_module(
    __name__, 'import OGBenchExpert from stable_worldmodel.policy'
)

__all__ = ['ExpertPolicy']
