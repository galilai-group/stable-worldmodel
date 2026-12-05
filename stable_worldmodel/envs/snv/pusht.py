"""``swm/PushT-v1`` on stable-envs' ``PushT``."""

from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.envs.snv.core import Adapter, Config, Record

_WS = 512


def _proprio(vector):
    return torch.cat([vector[:, :2], vector[:, -2:]], dim=-1)


class PushTAdapter(Adapter):
    """SWM PushT settings on stable-envs: ``resolution`` sets the frame
    size; the source info keys are info columns."""

    source_columns = True

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        resolution = kwargs.pop('resolution', None)
        config = super().configure(kwargs)
        if resolution is None:
            return config
        record = replace(config.record, render_size=int(resolution))
        return replace(config, record=record)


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
