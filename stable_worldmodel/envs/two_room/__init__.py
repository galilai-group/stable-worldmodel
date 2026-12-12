from stable_worldmodel.envs import lazy_exports

_PARAMS = ('render_mode', 'render_target', 'init_value')
"""Positional arguments of the old ``TwoRoomEnv`` classes."""

__getattr__ = lazy_exports(
    __name__,
    {'TwoRoomEnv': 'env', 'ExpertPolicy': 'expert_policy'},
)

__all__ = ['ExpertPolicy', 'TwoRoomEnv']
