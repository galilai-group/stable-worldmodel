"""The ``swm/Fetch*`` envs, with the arguments of the SWM classes."""

from stable_worldmodel.envs.snv import env_class
from stable_worldmodel.envs.snv.fetch import DEFAULT_VARIATIONS

FetchWrapper = env_class(
    'swm/FetchPush-v3',
    'FetchWrapper',
    ('env_id', 'init_value', 'resolution', 'render_mode', 'flatten'),
)

__all__ = ['DEFAULT_VARIATIONS', 'FetchWrapper']
