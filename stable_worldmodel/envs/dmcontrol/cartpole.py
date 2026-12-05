"""Deprecated: ``gym.make('swm/CartpoleDMControl-v0')`` runs on stable-envs."""

from ._deprecated import warn_module, wrapper

warn_module('cartpole')

CartpoleDMControlWrapper = wrapper('cartpole')

__all__ = ['CartpoleDMControlWrapper']
