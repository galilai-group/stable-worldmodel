"""The ``swm/Craftax*`` envs, with the arguments of the SWM classes."""

from stable_worldmodel.envs.snv import SnvEnv, env_class

_IDS = {
    'Craftax-Pixels-v1': 'swm/CraftaxPixels-v1',
    'Craftax-Symbolic-v1': 'swm/CraftaxSymbolic-v1',
    'Craftax-Classic-Pixels-v1': 'swm/CraftaxClassicPixels-v1',
    'Craftax-Classic-Symbolic-v1': 'swm/CraftaxClassicSymbolic-v1',
}


class CraftaxWrapper(SnvEnv):
    """The ``gym.make`` env of the upstream id ``env_name``; ``obs_shape``
    is not used."""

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
        SnvEnv.__init__(
            self,
            _IDS[env_name],
            render_mode=render_mode or 'rgb_array',
            seed=seed,
            backend=backend,
        )


CraftaxPixelsWrapper = env_class(
    'swm/CraftaxPixels-v1', 'CraftaxPixelsWrapper'
)
CraftaxSymbolicWrapper = env_class(
    'swm/CraftaxSymbolic-v1', 'CraftaxSymbolicWrapper'
)
CraftaxClassicPixelsWrapper = env_class(
    'swm/CraftaxClassicPixels-v1', 'CraftaxClassicPixelsWrapper'
)
CraftaxClassicSymbolicWrapper = env_class(
    'swm/CraftaxClassicSymbolic-v1', 'CraftaxClassicSymbolicWrapper'
)

__all__ = [
    'CraftaxClassicPixelsWrapper',
    'CraftaxClassicSymbolicWrapper',
    'CraftaxPixelsWrapper',
    'CraftaxSymbolicWrapper',
    'CraftaxWrapper',
]
