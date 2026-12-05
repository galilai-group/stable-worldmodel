"""The ``swm/Craftax*`` ids on stable-envs' Craftax classes."""

from __future__ import annotations

from dataclasses import replace
from functools import cached_property

import gymnasium as gym
import numpy as np

from stable_worldmodel.envs.snv.core import Adapter, Config, Record

_DEVICES = {'cpu': 'cpu', 'gpu': 'cuda', 'cuda': 'cuda'}
# Keys of the stable-envs source info that the SWM wrapper's info did not
# have.
_NOT_INFO = frozenset({'observation', 'achievements'})


class CraftaxAdapter(Adapter):
    """SWM Craftax settings on stable-envs.

    ``seed`` passes as it is: env ``i`` starts the episodes of the SWM
    wrapper made with ``seed + i``. ``backend``, the JAX backend of the SWM
    wrapper, sets the stable-envs device: ``'cpu'``, or ``'gpu'`` for CUDA.
    The variation leaves are the upstream ``EnvParams`` fields
    (``physics.*``) of stable-envs.

    The ``observation`` column comes from the step output where stable-envs
    gives it (the symbolic ids), and from the source info otherwise. The
    ``gym.make`` step info adds the keys of the upstream step info
    (``Achievements/<name>``, ``discount``, and ``score`` for
    Craftax-Classic) as 0-d arrays, as the SWM wrapper gave them; they are
    not ``World`` columns, as before. ``env.unwrapped.craftax_env`` is the
    upstream Craftax env of the id, as in the SWM wrapper.
    """

    exposed = ('craftax_env',)

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        backend = kwargs.pop('backend', None)
        config = super().configure(kwargs)
        if backend is None:
            return config
        device = _DEVICES.get(backend)
        if device is None:
            raise NotImplementedError(
                f'Craftax on stable-envs runs on cpu or gpu, not {backend!r}'
            )
        return replace(config, kwargs={**config.kwargs, 'device': device})

    def columns(self, state, out, source, rows):
        if out is not None and 'observation' in out.keys():
            return {'observation': out['observation']}
        return {'observation': source()['observation']}

    def gym_info(self, info, phase, source):
        if phase != 'step':
            return info
        values = source()
        for key in values.keys():
            if key not in _NOT_INFO:
                info[key] = values[key][0].cpu().numpy().copy()
        return info

    @cached_property
    def craftax_env(self):
        """The upstream Craftax env, made without auto reset."""
        from craftax.craftax_env import make_craftax_env_from_name

        name = type(self.pool.env).reference_id
        return make_craftax_env_from_name(name, auto_reset=False)


def _craftax(
    cls: str, shape: tuple[int, ...], render_size: tuple[int, int]
) -> Record:
    return Record(
        cls=cls,
        env_name=f'{cls}Wrapper',
        observation_space=gym.spaces.Box(
            low=0.0, high=1.0, shape=shape, dtype=np.float32
        ),
        observation=('observation',),
        render_size=render_size,
        adapter=CraftaxAdapter,
    )


RECORDS = {
    'swm/CraftaxPixels-v1': _craftax(
        'CraftaxPixels', (130, 110, 3), (130, 110)
    ),
    'swm/CraftaxSymbolic-v1': _craftax('CraftaxSymbolic', (8268,), (130, 110)),
    'swm/CraftaxClassicPixels-v1': _craftax(
        'CraftaxClassicPixels', (63, 63, 3), (63, 63)
    ),
    'swm/CraftaxClassicSymbolic-v1': _craftax(
        'CraftaxClassicSymbolic', (1345,), (63, 63)
    ),
}

__all__ = ['CraftaxAdapter', 'RECORDS']
