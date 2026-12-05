"""Deprecated: make the ``swm/Fetch*`` ids with ``gym.make`` or
``swm.World``; they run on stable-envs.

``FetchWrapper`` makes the same env as ``gym.make`` for one release and
takes the arguments of the old class; ``env_id`` and ``flatten`` choose the
task, the reward and the observation.
"""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module
from stable_worldmodel.envs.snv.fetch import (
    FETCH_DEFAULT_VARIATIONS as DEFAULT_VARIATIONS,
)

deprecated_module(
    'stable_worldmodel.envs.gymnasium_robotics',
    "make the env with gym.make('swm/FetchPush-v3') or swm.World with a "
    'swm/Fetch* id',
)

FetchWrapper = deprecated_env(
    'swm/FetchPush-v3',
    'FetchWrapper',
    ('env_id', 'init_value', 'resolution', 'render_mode', 'flatten'),
)

__all__ = ['DEFAULT_VARIATIONS', 'FetchWrapper']
