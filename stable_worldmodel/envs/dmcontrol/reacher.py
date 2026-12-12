"""The ``swm/ReacherDMControl-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.dmcontrol import _TASK_PARAMS
from stable_worldmodel.envs.snv import env_class

ReacherDMControlWrapper = env_class(
    'swm/ReacherDMControl-v0', 'ReacherDMControlWrapper', _TASK_PARAMS
)

__all__ = ['ReacherDMControlWrapper']
