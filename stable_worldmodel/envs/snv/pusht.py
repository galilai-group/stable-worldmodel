"""``swm/PushT-v1`` on stable-envs' ``PushT``."""

from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.envs.snv.core import Adapter, Config, Record

_WS = 512

# SWM PushT arguments that the stable-envs pin takes only at the SWM
# default (stable-envs follow-up: block_cog, damping, relative).
_DEFAULT_ONLY = {'block_cog': None, 'damping': None, 'relative': True}


def _proprio(vector):
    return torch.cat([vector[:, :2], vector[:, -2:]], dim=-1)


def _is_default(value, default) -> bool:
    if default is None:
        return value is None
    return value is not None and bool(np.all(np.asarray(value) == default))


class PushTAdapter(Adapter):
    """SWM PushT settings on stable-envs.

    ``resolution`` sets the frame size, ``render_action`` and
    ``with_target`` pass as they are, and ``init_value`` sets the defaults
    of the variation leaves, which have the SWM names. ``block_cog``,
    ``damping`` and ``relative`` work only at their SWM defaults: the
    stable-envs pin does not have them. The ``state`` and ``goal_state``
    reset options take one value for every env at this pin.
    """

    source_columns = True

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        for name, default in _DEFAULT_ONLY.items():
            if name in kwargs and not _is_default(kwargs.pop(name), default):
                raise NotImplementedError(
                    f'swm/PushT-v1 on stable-envs takes only '
                    f'{name}={default!r}: stable-envs PushT has no {name} '
                    'setting yet'
                )
        resolution = kwargs.pop('resolution', None)
        config = super().configure(kwargs)
        if resolution is None:
            return config
        record = replace(config.record, render_size=int(resolution))
        return replace(config, record=record)

    def reset_options(self, options, rows):
        for key in ('state', 'goal_state'):
            if key in options and np.ndim(options[key]) > 1:
                raise NotImplementedError(
                    f'swm/PushT-v1 on stable-envs takes one {key} reset '
                    'option for every env: stable-envs PushT has no '
                    f'per-env {key} yet'
                )
        return options

    def dataset_options(self, init_row, goal_row):
        return {
            'state': np.asarray(init_row['state'], np.float64),
            'goal_state': np.asarray(goal_row['goal_state'], np.float64),
        }


PUSHT = Record(
    cls='PushT',
    env_name='PushT',
    observation_space=gym.spaces.Dict(
        {
            'proprio': gym.spaces.Box(
                low=np.array([0, 0, -_WS, -_WS]),
                high=np.array([_WS, _WS, _WS, _WS]),
                dtype=np.float64,
            ),
            'state': gym.spaces.Box(
                low=np.array([0, 0, 0, 0, 0, -_WS, -_WS]),
                high=np.array([_WS, _WS, _WS, _WS, np.pi * 2, _WS, _WS]),
                dtype=np.float64,
            ),
        }
    ),
    observation=('proprio', 'state'),
    info=('goal_state', 'goal_proprio'),
    names={
        'state': 'current.observation',
        'goal_state': 'current.goal.value',
        'proprio': lambda s: _proprio(s.state),
        'goal_proprio': lambda s: _proprio(s.goal_state),
        'agent.position': 'current.body.agent.position',
        'agent.velocity': 'current.body.agent.velocity',
        'block.position': 'current.body.block.position',
        'block.angle': 'current.body.block.angle',
        'action_scale': 100,
    },
    goal=True,
    adapter=PushTAdapter,
)

RECORDS = {'swm/PushT-v1': PUSHT}

__all__ = ['PUSHT', 'PushTAdapter', 'RECORDS']
