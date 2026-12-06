"""Deprecated: the DM Control ids run on ``SnvEnv``."""

import numpy as np

from stable_worldmodel.envs.dmcontrol import _USE
from stable_worldmodel.envs.snv import SnvEnv as DMControlWrapper
from stable_worldmodel.envs.snv import deprecated_module

deprecated_module(__name__, _USE)


def get_obs_shape(env):
    """Size of the flat observation of a dm_control env, as a 1-tuple."""
    spec = env.observation_spec().values()
    return (int(sum(np.prod(v.shape) for v in spec)),)


__all__ = ['DMControlWrapper', 'get_obs_shape']
