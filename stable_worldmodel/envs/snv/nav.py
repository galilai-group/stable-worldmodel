"""``swm/TwoRoom-v1`` on stable-envs' ``TwoRoom``."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.envs.snv.core import (
    Adapter,
    Config,
    Record,
    first_column,
    flat_cat,
    refused,
)


def _two_room_doors(s):
    """Door centres of the reset observation, as stable-envs TwoRoom
    encodes them; stable-envs gives no task outputs for a State yet."""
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
    """float64 distance with the rounding of the 2-element CPU
    ``torch.norm`` of the SWM env, as stable-envs computes it in step."""
    delta = (s.agent.position - s.target.position).double()
    first = delta[:, 0].square().float()
    squared = torch.addcmul(first.double(), delta[:, 1], delta[:, 1]).float()
    return squared.double().sqrt().float().double()


class TwoRoomAdapter(Adapter):
    """SWM TwoRoom settings on stable-envs.

    ``render_target=True`` sets the default of the
    ``rendering.render_target`` leaf. A step reads the observation and
    the info columns from the stable-envs step output. A dataset row starts
    the agent at ``pos_agent`` (or ``proprio``) and puts the target at the
    goal row's ``goal_pos_agent`` (or ``goal_proprio``), as the
    ``_set_state`` and ``_set_goal_state`` calls of
    ``scripts/plan/config/tworoom.yaml`` did.
    """

    dataset_callables = frozenset({'_set_state', '_set_goal_state'})
    legacy = {
        '_set_state': refused('_set_state'),
        '_set_goal_state': refused('_set_goal_state'),
    }

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        if kwargs.pop('render_target', False):
            init_value = dict(kwargs.get('init_value') or {})
            init_value.setdefault('rendering.render_target', 1)
            kwargs['init_value'] = init_value
        return super().configure(kwargs)

    def columns(self, state, out, source, rows):
        if out is None:
            return super().columns(state, out, source, rows)
        info = out['info']
        cols = {'observation': out['observation']}
        cols.update({k: info[k] for k in self.record.info})
        return cols

    def dataset_options(self, init_row, goal_row, callables=None):
        return {
            'state': first_column(init_row, 'pos_agent', 'proprio'),
            'target_state': first_column(
                goal_row, 'goal_pos_agent', 'goal_proprio'
            ),
        }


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
        'observation': lambda s: flat_cat(
            s.agent.position, s.target.position, _two_room_doors(s)
        ),
        'distance_to_target': _distance,
        'wall_pos': 112.0,
    },
    adapter=TwoRoomAdapter,
)

RECORDS = {'swm/TwoRoom-v1': TWO_ROOM}

__all__ = ['RECORDS', 'TWO_ROOM', 'TwoRoomAdapter']
