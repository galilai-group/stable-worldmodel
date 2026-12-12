"""The ``swm/CheetahDMControl-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.dmcontrol import _TASK_PARAMS
from stable_worldmodel.envs.snv import env_class

CheetahDMControlWrapper = env_class(
    'swm/CheetahDMControl-v0', 'CheetahDMControlWrapper', _TASK_PARAMS
)

__all__ = ['CheetahDMControlWrapper']
