"""Deprecated: ``gym.make('swm/WalkerDMControl-v0')`` runs on stable-envs."""

from ._deprecated import warn_module, wrapper

warn_module('walker')

WalkerDMControlWrapper = wrapper('walker')

__all__ = ['WalkerDMControlWrapper']
