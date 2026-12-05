"""Deprecated: make the Craftax envs with ``gym.make('swm/Craftax...')``.

The ``swm/Craftax*`` ids run on stable-envs. These names make the same
env as ``gym.make`` for one release.
"""

import warnings

from stable_worldmodel.envs.snv.env import SnvEnv

warnings.warn(
    'stable_worldmodel.envs.craftax.craftax is deprecated; make the env '
    "with gym.make('swm/CraftaxPixels-v1') and the other swm/Craftax ids",
    DeprecationWarning,
    stacklevel=2,
)


def _wrapper(name: str, env_id: str) -> type[SnvEnv]:
    def __init__(self, render_mode='rgb_array', **kwargs):
        SnvEnv.__init__(self, env_id, render_mode=render_mode, **kwargs)

    return type(name, (SnvEnv,), {'__init__': __init__})


CraftaxPixelsWrapper = _wrapper('CraftaxPixelsWrapper', 'swm/CraftaxPixels-v1')
CraftaxSymbolicWrapper = _wrapper(
    'CraftaxSymbolicWrapper', 'swm/CraftaxSymbolic-v1'
)
CraftaxClassicPixelsWrapper = _wrapper(
    'CraftaxClassicPixelsWrapper', 'swm/CraftaxClassicPixels-v1'
)
CraftaxClassicSymbolicWrapper = _wrapper(
    'CraftaxClassicSymbolicWrapper', 'swm/CraftaxClassicSymbolic-v1'
)

__all__ = [
    'CraftaxClassicPixelsWrapper',
    'CraftaxClassicSymbolicWrapper',
    'CraftaxPixelsWrapper',
    'CraftaxSymbolicWrapper',
]
