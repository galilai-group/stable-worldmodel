"""Deprecated: ``gym.make('swm/ManipulatorDMControl-v0')`` runs on stable-envs."""

from ._deprecated import warn_module, wrapper

warn_module('manipulator')

ManipulatorDMControlWrapper = wrapper('manipulator')

__all__ = ['ManipulatorDMControlWrapper']
