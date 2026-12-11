"""Deprecated: make the ``swm/Craftax*`` ids with ``gym.make``."""

import warnings

from stable_worldmodel.envs.snv import (
    SnvEnv,
    deprecated_env,
    deprecated_module,
)

deprecated_module(
    __name__,
    "make the env with gym.make('swm/CraftaxPixels-v1') and the other "
    'swm/Craftax ids',
)

_IDS = {
    'Craftax-Pixels-v1': 'swm/CraftaxPixels-v1',
    'Craftax-Symbolic-v1': 'swm/CraftaxSymbolic-v1',
    'Craftax-Classic-Pixels-v1': 'swm/CraftaxClassicPixels-v1',
    'Craftax-Classic-Symbolic-v1': 'swm/CraftaxClassicSymbolic-v1',
}


class CraftaxWrapper(SnvEnv):
    """Deprecated: the ``gym.make`` env of the upstream id ``env_name``;
    ``obs_shape`` is not used."""

    def __init__(
        self,
        env_name,
        obs_shape=None,
        seed=0,
        backend=None,
        render_mode=None,
    ):
        if env_name not in _IDS:
            raise NotImplementedError(
                f'CraftaxWrapper on stable-envs takes one of {sorted(_IDS)}, '
                f'not {env_name!r}'
            )
        warnings.warn(
            f'CraftaxWrapper is deprecated; use gym.make({_IDS[env_name]!r})',
            DeprecationWarning,
            stacklevel=2,
        )
        SnvEnv.__init__(
            self,
            _IDS[env_name],
            render_mode=render_mode or 'rgb_array',
            seed=seed,
            backend=backend,
        )


CraftaxPixelsWrapper = deprecated_env(
    'swm/CraftaxPixels-v1', 'CraftaxPixelsWrapper'
)
CraftaxSymbolicWrapper = deprecated_env(
    'swm/CraftaxSymbolic-v1', 'CraftaxSymbolicWrapper'
)
CraftaxClassicPixelsWrapper = deprecated_env(
    'swm/CraftaxClassicPixels-v1', 'CraftaxClassicPixelsWrapper'
)
CraftaxClassicSymbolicWrapper = deprecated_env(
    'swm/CraftaxClassicSymbolic-v1', 'CraftaxClassicSymbolicWrapper'
)

__all__ = [
    'CraftaxClassicPixelsWrapper',
    'CraftaxClassicSymbolicWrapper',
    'CraftaxPixelsWrapper',
    'CraftaxSymbolicWrapper',
    'CraftaxWrapper',
]
