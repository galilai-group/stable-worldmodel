"""Deprecated: make ``swm/OGBCube-v0`` with ``gym.make`` or ``World``."""

from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, 'make swm/OGBCube-v0 with gym.make or World')

CubeEnv = deprecated_env(
    'swm/OGBCube-v0',
    'CubeEnv',
    ('env_type', 'ob_type', 'permute_blocks', 'multiview', 'height', 'width'),
)

__all__ = ['CubeEnv']
