"""The ``swm/OGBScene-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.snv import env_class

SceneEnv = env_class(
    'swm/OGBScene-v0',
    'SceneEnv',
    ('env_type', 'ob_type', 'permute_blocks', 'multiview'),
)

__all__ = ['SceneEnv']
