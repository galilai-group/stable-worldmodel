"""The ``swm/ManipulatorDMControl-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.dmcontrol import _PARAMS
from stable_worldmodel.envs.snv import env_class

ManipulatorDMControlWrapper = env_class(
    'swm/ManipulatorDMControl-v0', 'ManipulatorDMControlWrapper', _PARAMS
)

__all__ = ['ManipulatorDMControlWrapper']
