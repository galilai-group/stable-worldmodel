"""Deprecated: import ``DMCExpertPolicy`` from ``stable_worldmodel.policy``."""

import warnings

from stable_worldmodel.policy.experts.dmc import (
    DMCExpertPolicy as ExpertPolicy,
)
from stable_worldmodel.policy.experts.dmc import SB3Normalizer

warnings.warn(
    'stable_worldmodel.envs.dmcontrol.expert_policy is deprecated; import '
    'DMCExpertPolicy from stable_worldmodel.policy',
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ['ExpertPolicy', 'SB3Normalizer']
