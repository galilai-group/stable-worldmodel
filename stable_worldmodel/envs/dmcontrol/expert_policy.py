"""Old import path of ``stable_worldmodel.policy.DMCExpert``."""

from stable_worldmodel.policy.experts.dmc import DMCExpert as ExpertPolicy
from stable_worldmodel.policy.experts.dmc import SB3Normalizer

__all__ = ['ExpertPolicy', 'SB3Normalizer']
