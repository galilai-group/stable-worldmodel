"""Deprecated: ``gym.make('swm/ReacherDMControl-v0')`` runs on stable-envs."""

from ._deprecated import warn_module, wrapper

warn_module('reacher')

ReacherDMControlWrapper = wrapper('reacher')

__all__ = ['ReacherDMControlWrapper']
