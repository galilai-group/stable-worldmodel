"""Deprecated: make ``swm/HumanoidDMControl-v0`` with ``gym.make``."""

from stable_worldmodel.envs.dmcontrol import _TASK_PARAMS, _USE
from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, _USE)

HumanoidDMControlWrapper = deprecated_env(
    'swm/HumanoidDMControl-v0', 'HumanoidDMControlWrapper', _TASK_PARAMS
)

__all__ = ['HumanoidDMControlWrapper']
