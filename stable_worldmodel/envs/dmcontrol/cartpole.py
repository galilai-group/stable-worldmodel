"""The ``swm/CartpoleDMControl-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.dmcontrol import _PARAMS
from stable_worldmodel.envs.snv import env_class

CartpoleDMControlWrapper = env_class(
    'swm/CartpoleDMControl-v0', 'CartpoleDMControlWrapper', _PARAMS
)

__all__ = ['CartpoleDMControlWrapper']
