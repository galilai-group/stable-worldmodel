"""``swm/PushT-v1`` on stable-envs' ``PushT``."""

from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.envs.snv.core import (
    Adapter,
    Config,
    Native,
    SET_STATE,
    Record,
    VariationMap,
    refused,
)

_WS = 512
_ACTION_SPACE = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
DEFAULT_VARIATIONS = (
    'agent.start_position',
    'block.start_position',
    'block.angle',
)
"""Leaves that a PushT reset without the ``variation`` option draws, as in
the SWM env and stable-envs."""


def _proprio(vector):
    return torch.cat([vector[:, :2], vector[:, -2:]], dim=-1)


def _seven(value):
    """A PushT state of 7 values; 5 values get zero agent velocity."""
    value = np.asarray(value, np.float64)
    if value.shape[-1:] == (5,):
        pad = np.zeros((*value.shape[:-1], 2))
        value = np.concatenate([value, pad], axis=-1)
    return value


class PushTAdapter(Adapter):
    """SWM PushT settings on stable-envs.

    ``resolution`` sets the frame size. ``render_action``, ``with_target``,
    ``block_cog`` and ``damping`` pass to stable-envs as they are
    (``damping`` None or 0 keeps Pymunk's damping at 0).
    ``relative=False`` makes an action the target position of the agent in
    pixels. The action space is ``[-1, 1]`` for both values of ``relative``.
    ``init_value`` sets the defaults of the variation leaves, which have
    the SWM names. The ``state`` and ``goal_state`` reset options take one
    value for every env or one value per env.
    """

    source_columns = True
    dataset_callables = frozenset(SET_STATE)
    legacy = {name: refused(name) for name in SET_STATE}

    def make_variation(self) -> VariationMap:
        return Native(default=DEFAULT_VARIATIONS)

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        if 'relative' in kwargs:
            kwargs['relative'] = bool(kwargs['relative'])
        resolution = kwargs.pop('resolution', None)
        config = super().configure(kwargs)
        record = config.record
        if resolution is not None:
            record = replace(record, render_size=int(resolution))
        if kwargs.get('relative') is False:
            record = replace(record, action_space=_ACTION_SPACE)
        return replace(config, record=record)

    def reset_options(self, options, rows, state):
        options = dict(options)
        if 'state' in options:
            options['state'] = _seven(options['state'])
        if 'goal_state' in options:
            options['goal_state'] = np.asarray(options['goal_state'], float)
        return options

    def dataset_options(self, init_row, goal_row, callables=None):
        return {
            'state': _seven(init_row['state']),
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

__all__ = ['DEFAULT_VARIATIONS', 'PUSHT', 'PushTAdapter', 'RECORDS']
