"""Deprecated: import ``DMCExpert`` from ``stable_worldmodel.policy``."""

from stable_worldmodel.envs.snv import deprecated_module
from stable_worldmodel.policy.experts.dmc import DMCExpert as ExpertPolicy
from stable_worldmodel.policy.experts.dmc import SB3Normalizer

deprecated_module(__name__, 'import DMCExpert from stable_worldmodel.policy')

__all__ = ['ExpertPolicy', 'SB3Normalizer']
