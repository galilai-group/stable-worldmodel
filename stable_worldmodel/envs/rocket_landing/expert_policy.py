"""Deprecated: import ``RocketLandingExpert`` from
``stable_worldmodel.policy``."""

from stable_worldmodel.envs.snv.env import deprecated_module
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

deprecated_module(
    'stable_worldmodel.envs.rocket_landing.expert_policy',
    'import RocketLandingExpert from stable_worldmodel.policy',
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
