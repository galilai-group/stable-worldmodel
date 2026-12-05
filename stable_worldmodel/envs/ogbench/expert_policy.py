"""Deprecated: import ``OGBenchExpert`` from ``stable_worldmodel.policy``."""

import warnings

from stable_worldmodel.policy.experts.ogbench import (
    OGBenchExpert as ExpertPolicy,
)

warnings.warn(
    'stable_worldmodel.envs.ogbench.expert_policy is deprecated; import '
    'OGBenchExpert from stable_worldmodel.policy',
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ['ExpertPolicy']
