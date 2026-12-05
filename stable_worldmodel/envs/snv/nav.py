"""``swm/TwoRoom-v1`` on stable-envs' ``TwoRoom``."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.envs.snv.core import Adapter, Config, Record


def _cat(*parts):
    return torch.cat([p.reshape(p.shape[0], -1) for p in parts], dim=-1)


def _two_room_doors(s):
    along = s.door.position.float()
    wall = torch.full_like(along, float(s.wall_pos))
    vertical = s.wall.axis.reshape(-1, 1) > 0
    doors = torch.stack(
        (
            torch.where(vertical, wall, along),
            torch.where(vertical, along, wall),
        ),
        dim=-1,
    )
    slots = torch.arange(along.shape[-1], device=along.device)
    live = slots < s.door.number.reshape(-1, 1)
    return doors.masked_fill(~live[..., None], 0.0)


def _distance(s):
    return (s.agent.position - s.target.position).norm(dim=-1).double()


class TwoRoomAdapter(Adapter):
    """SWM TwoRoom settings on stable-envs: ``render_target=True`` sets
    the default of the ``rendering.render_target`` leaf."""

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        if kwargs.pop('render_target', False):
            init_value = dict(kwargs.get('init_value') or {})
            init_value.setdefault('rendering.render_target', 1)
            kwargs['init_value'] = init_value
        return super().configure(kwargs)


TWO_ROOM = Record(
    cls='TwoRoom',
    env_name='TwoRoom',
    observation_space=gym.spaces.Box(
        low=0, high=224, shape=(10,), dtype=np.float32
    ),
    observation=('observation',),
    info=('proprio', 'state', 'goal_state', 'distance_to_target'),
    names={
        'proprio': 'agent.position',
        'state': 'agent.position',
        'goal_state': 'target.position',
        'observation': lambda s: _cat(
            s.agent.position, s.target.position, _two_room_doors(s)
        ),
        'distance_to_target': _distance,
        'wall_pos': 112.0,
    },
    adapter=TwoRoomAdapter,
)

RECORDS = {'swm/TwoRoom-v1': TWO_ROOM}

__all__ = ['RECORDS', 'TWO_ROOM', 'TwoRoomAdapter']
