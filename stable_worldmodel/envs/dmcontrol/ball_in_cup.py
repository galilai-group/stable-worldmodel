"""Deprecated: ``gym.make('swm/BallInCupDMControl-v0')`` runs on stable-envs."""

from ._deprecated import warn_module, wrapper

warn_module('ball_in_cup')

BallInCupDMControlWrapper = wrapper('ball_in_cup')

__all__ = ['BallInCupDMControlWrapper']
