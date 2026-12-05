"""Deprecated: ``gym.make('swm/FingerDMControl-v0')`` runs on stable-envs."""

from ._deprecated import warn_module, wrapper

warn_module('finger')

FingerDMControlWrapper = wrapper('finger')

__all__ = ['FingerDMControlWrapper']
