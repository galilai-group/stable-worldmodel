"""Deprecated: import ``OGBenchExpert`` from ``stable_worldmodel.policy``."""

from stable_worldmodel.envs.snv.env import deprecated_module
from stable_worldmodel.policy.experts.ogbench import (
    OGBenchExpert as ExpertPolicy,
)

deprecated_module(
    'stable_worldmodel.envs.ogbench.expert_policy',
    'import OGBenchExpert from stable_worldmodel.policy',
)

__all__ = ['ExpertPolicy']
