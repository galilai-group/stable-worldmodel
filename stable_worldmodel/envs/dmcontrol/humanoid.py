"""The ``swm/HumanoidDMControl-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.dmcontrol import _TASK_PARAMS
from stable_worldmodel.envs.snv import env_class

HumanoidDMControlWrapper = env_class(
    'swm/HumanoidDMControl-v0', 'HumanoidDMControlWrapper', _TASK_PARAMS
)

__all__ = ['HumanoidDMControlWrapper']
