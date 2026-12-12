"""The ``swm/QuadrupedDMControl-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.dmcontrol import _TASK_PARAMS
from stable_worldmodel.envs.snv import env_class

QuadrupedDMControlWrapper = env_class(
    'swm/QuadrupedDMControl-v0', 'QuadrupedDMControlWrapper', _TASK_PARAMS
)

__all__ = ['QuadrupedDMControlWrapper']
