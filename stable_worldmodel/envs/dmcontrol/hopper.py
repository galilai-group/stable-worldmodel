"""Deprecated: ``gym.make('swm/HopperDMControl-v0')`` runs on stable-envs."""

from ._deprecated import warn_module, wrapper

warn_module('hopper')

HopperDMControlWrapper = wrapper('hopper')

__all__ = ['HopperDMControlWrapper']
