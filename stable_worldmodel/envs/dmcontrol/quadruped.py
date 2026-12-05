"""Deprecated: ``gym.make('swm/QuadrupedDMControl-v0')`` runs on stable-envs."""

from ._deprecated import warn_module, wrapper

warn_module('quadruped')

QuadrupedDMControlWrapper = wrapper('quadruped')

__all__ = ['QuadrupedDMControlWrapper']
