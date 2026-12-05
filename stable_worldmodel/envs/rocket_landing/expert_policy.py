"""Deprecated: import ``RocketLandingExpert`` from
``stable_worldmodel.policy``."""

import warnings

from stable_worldmodel.policy.experts.rocket_landing import (
    AttitudeController,
    ControllerParams,
    ConvexMPCGuidance,
    FuelEstimator,
    RocketLandingGNC,
    TrackingController,
    clamp01,
    parse_observation,
)
from stable_worldmodel.policy.experts.rocket_landing import (
    RocketLandingExpert as ExpertPolicy,
)

warnings.warn(
    'stable_worldmodel.envs.rocket_landing.expert_policy is deprecated; '
    'import RocketLandingExpert from stable_worldmodel.policy',
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    'AttitudeController',
    'ControllerParams',
    'ConvexMPCGuidance',
    'ExpertPolicy',
    'FuelEstimator',
    'RocketLandingGNC',
    'TrackingController',
    'clamp01',
    'parse_observation',
]
