"""Deprecated: make ``swm/OGBScene-v0`` with ``gym.make`` or ``World``."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.ogbench.scene_env',
    'make swm/OGBScene-v0 with gym.make or World',
)

SceneEnv = deprecated_env(
    'swm/OGBScene-v0',
    'SceneEnv',
    ('env_type', 'ob_type', 'permute_blocks', 'multiview'),
)

__all__ = ['SceneEnv']
