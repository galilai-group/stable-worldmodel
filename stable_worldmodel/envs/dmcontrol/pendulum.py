"""Deprecated: ``gym.make('swm/PendulumDMControl-v0')`` runs on stable-envs."""

from ._deprecated import warn_module, wrapper

warn_module('pendulum')

PendulumDMControlWrapper = wrapper('pendulum')

__all__ = ['PendulumDMControlWrapper']
