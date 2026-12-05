"""Navigation ids on stable-envs: ``swm/TwoRoom-v1``,
``swm/Piecewise-v0`` and ``swm/SimplePointMaze-v0``."""

from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.envs.snv.core import (
    Adapter,
    Config,
    Leaf,
    Native,
    Record,
    VariationMap,
    first_column,
    flat_cat,
)

_first = first_column


def _cat(*parts):
    return torch.cat([p.reshape(p.shape[0], -1) for p in parts], dim=-1)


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


def _with_names(config: Config, **names) -> Config:
    record = replace(config.record, names={**config.record.names, **names})
    return replace(config, record=record)


class PiecewiseAdapter(TwoRoomAdapter):
    """SWM Piecewise settings on stable-envs.

    ``grid_n`` goes to the constructor and is a state name.
    ``render_target=True`` sets the default of the
    ``rendering.render_target`` leaf. The ``state`` and ``target_state``
    reset options pass as they are. A dataset row starts the agent at
    ``proprio`` (or ``state``) and puts the target at the goal row's
    ``goal_proprio`` (or ``goal_state``), as the env's ``_set_state`` and
    ``_set_goal_state`` did.
    """

    def configure(self, kwargs) -> Config:
        flag = bool(kwargs.get('render_target', False))
        config = super().configure(kwargs)
        grid_n = config.kwargs.get('grid_n', 2)
        return _with_names(config, grid_n=grid_n, render_target_flag=flag)

    def dataset_options(self, init_row, goal_row):
        return {
            'state': _first(init_row, 'proprio', 'state'),
            'target_state': _first(goal_row, 'goal_proprio', 'goal_state'),
        }


PIECEWISE = Record(
    cls='Piecewise',
    env_name='Piecewise',
    observation_space=gym.spaces.Box(
        low=0, high=224, shape=(4,), dtype=np.float32
    ),
    observation=('observation',),
    info=('proprio', 'state', 'goal_state', 'distance_to_target'),
    names={
        'proprio': 'agent.position',
        'state': 'agent.position',
        'goal_state': 'target.position',
        'agent_position': 'agent.position',
        'target_position': 'target.position',
        'observation': lambda s: _cat(s.agent.position, s.target.position),
        'distance_to_target': _distance,
        'BORDER_SIZE': 14,
        'IMG_SIZE': 224,
    },
    adapter=PiecewiseAdapter,
)

_WALLS = {
    'max_walls': 6,
    'min_walls': 4,
    'wall_min_size': 0.5,
    'wall_max_size': 1.5,
}
# SWM keeps these leaves as 0-d values; stable-envs keeps them as (1,).
_SCALARS = {
    'agent.radius': (0.05, 0.5, 0.1),
    'agent.speed': (0.05, 2.0, 1.0),
    'goal.radius': (0.05, 0.5, 0.2),
}


def _scalar(low, high, init):
    from stable_worldmodel import spaces as swm_spaces

    return swm_spaces.Box(
        low=low,
        high=high,
        shape=(),
        dtype=np.float32,
        init_value=np.array(init, np.float32),
    )


def _column(value):
    return np.asarray(value, np.float32)[..., None]


class _MazeVariation(Native):
    """The stable-envs leaves, with the SWM shape of the 0-d leaves.

    The ``variation`` names go to stable-envs as they are: stable-envs
    draws ``'all'`` and a group with the rules of a group, as the SWM env
    did, and the draws differ from those of the group's leaves one by one.
    """

    def __init__(self):
        super().__init__(exclude=('rendering.show_goal',))

    def expand_spec(self, env):
        spec = super().expand_spec(env)
        for name, bounds in _SCALARS.items():
            spec[name] = Leaf(
                space=_scalar(*bounds), path=name, to_snv=_column
            )
        return spec

    def options(self, options, rows, seeds, given):
        names = options.get('variation')
        out, pending = super().options(options, rows, seeds, given)
        if names is not None:
            out['variation'] = list(dict.fromkeys(names))
        return out, pending


class SimplePointMazeAdapter(Adapter):
    """SWM SimplePointMaze settings on stable-envs.

    ``max_walls``, ``min_walls``, ``wall_min_size`` and ``wall_max_size``
    go to the constructor and are state names. ``show_goal=False`` sets
    the stable-envs leaf ``rendering.show_goal`` to 0; that leaf is not an
    SWM leaf. A dataset row starts the agent at ``observation`` and puts
    the goal at the goal row's ``goal_observation``, through the
    ``agent.position`` and ``goal.position`` leaves. The goal must keep the
    wall rule: a goal disc that touches a wall raises ``ValueError``.
    """

    def make_variation(self) -> VariationMap:
        return _MazeVariation()

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        self._show_goal = bool(kwargs.pop('show_goal', True))
        config = super().configure(kwargs)
        self._init_value = config.init_value
        settings = {k: config.kwargs.get(k, v) for k, v in _WALLS.items()}
        config = replace(config, init_value={})
        return _with_names(config, show_goal=self._show_goal, **settings)

    def bind(self, pool) -> None:
        super().bind(pool)
        install = self.variation.set_init_value(self._init_value)
        if not self._show_goal:
            install['rendering.show_goal'] = 0
        if install:
            pool.env.set_variation(install)

    def columns(self, state, out, source, rows):
        if out is None:
            return super().columns(state, out, source, rows)
        return {'observation': out['observation']}

    def dataset_options(self, init_row, goal_row):
        return {
            'variation_values': {
                'agent.position': _first(init_row, 'observation'),
                'goal.position': _first(goal_row, 'goal_observation'),
            }
        }


SIMPLE_POINT_MAZE = Record(
    cls='SimplePointMaze',
    env_name=None,
    observation_space=gym.spaces.Box(
        low=np.array([0.0, 0.0], dtype=np.float32),
        high=np.array([5.0, 5.0], dtype=np.float32),
        shape=(2,),
        dtype=np.float32,
    ),
    observation=('observation',),
    names={
        'observation': lambda s: s.agent.position.float(),
        'state': lambda s: s.agent.position.float(),
        'width': 5.0,
        'height': 5.0,
    },
    goal=True,
    render_size=500,
    adapter=SimplePointMazeAdapter,
)

RECORDS = {
    'swm/TwoRoom-v1': TWO_ROOM,
    'swm/Piecewise-v0': PIECEWISE,
    'swm/SimplePointMaze-v0': SIMPLE_POINT_MAZE,
}

__all__ = [
    'PIECEWISE',
    'RECORDS',
    'SIMPLE_POINT_MAZE',
    'TWO_ROOM',
    'PiecewiseAdapter',
    'SimplePointMazeAdapter',
    'TwoRoomAdapter',
]
