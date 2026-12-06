"""Deprecated: the DM Control ids run on ``SnvEnv``."""

import numpy as np

from stable_worldmodel.envs.snv.env import deprecated_module
from stable_worldmodel.envs.snv.env import SnvEnv as DMControlWrapper

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.dmcontrol',
    "make the env with gym.make('swm/<Domain>DMControl-v0')",
)


def get_obs_shape(env):
    """Size of the flat observation of a dm_control env, as a 1-tuple."""
    obs_shp = []
    for v in env.observation_spec().values():
        try:
            shp = np.prod(v.shape)
        except Exception:
            shp = 1
        obs_shp.append(shp)
    return (int(np.sum(obs_shp)),)


__all__ = ['DMControlWrapper', 'get_obs_shape']
