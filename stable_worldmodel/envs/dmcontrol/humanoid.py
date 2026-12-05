"""Deprecated: ``gym.make('swm/HumanoidDMControl-v0')`` runs on stable-envs."""

from ._deprecated import warn_module, wrapper

warn_module('humanoid')

HumanoidDMControlWrapper = wrapper('humanoid')

__all__ = ['HumanoidDMControlWrapper']
