"""The ``swm/OGBCube-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.snv import env_class

CubeEnv = env_class(
    'swm/OGBCube-v0',
    'CubeEnv',
    ('env_type', 'ob_type', 'permute_blocks', 'multiview', 'height', 'width'),
)

__all__ = ['CubeEnv']
