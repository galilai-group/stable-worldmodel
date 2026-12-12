"""The ``swm/WalkerDMControl-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.dmcontrol import _TASK_PARAMS
from stable_worldmodel.envs.snv import env_class

WalkerDMControlWrapper = env_class(
    'swm/WalkerDMControl-v0', 'WalkerDMControlWrapper', _TASK_PARAMS
)

__all__ = ['WalkerDMControlWrapper']
