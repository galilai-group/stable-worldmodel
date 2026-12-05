"""Deprecated: ``gym.make('swm/CheetahDMControl-v0')`` runs on stable-envs."""

from ._deprecated import warn_module, wrapper

warn_module('cheetah')

CheetahDMControlWrapper = wrapper('cheetah')

__all__ = ['CheetahDMControlWrapper']
