"""Deprecated: ``gym.make('swm/AcrobotDMControl-v0')`` runs on stable-envs."""

from ._deprecated import warn_module, wrapper

warn_module('acrobot')

AcrobotDMControlWrapper = wrapper('acrobot')

__all__ = ['AcrobotDMControlWrapper']
