"""Deprecated: make the ``swm/Fetch*`` ids with ``gym.make``."""

from stable_worldmodel.envs.snv import deprecated_env, deprecated_module
from stable_worldmodel.envs.snv.fetch import DEFAULT_VARIATIONS

deprecated_module(
    __name__,
    "make the env with gym.make('swm/FetchPush-v3') or another swm/Fetch* id",
)

FetchWrapper = deprecated_env(
    'swm/FetchPush-v3',
    'FetchWrapper',
    ('env_id', 'init_value', 'resolution', 'render_mode', 'flatten'),
)

__all__ = ['DEFAULT_VARIATIONS', 'FetchWrapper']
