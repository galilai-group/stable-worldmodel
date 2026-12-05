"""``swm/*`` ids that run on one batched stable-envs environment.

``World`` steps every env of these ids with one ``stable_envs`` environment
(see :class:`stable_worldmodel.world.snv_pool.SnvPool`), and ``gym.make``
returns :class:`SnvEnv`, a single env over the same pool. Each
:class:`Record` tells how SWM settings and names map to stable-envs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
import torch


@dataclass(frozen=True)
class Record:
    """How one ``swm/*`` id runs on stable-envs.

    Attributes:
        cls: stable-envs class name, as ``stable_envs.make`` takes it.
        env_name: Value of the ``env_name`` info column, or None if the
            SWM env has no such column.
        observation_space: Space of the observation of one env.
        observation: State names that make the observation, in order. One
            name ``'observation'`` gives an array observation; other names
            give a dict observation. Each name is also an info column.
        info: Other state names that are info columns.
        names: Names of the state router that are not State fields or
            variation leaves. A string is a dotted alias, a callable takes
            the router and returns a ``(num_envs, ...)`` tensor, and any
            other value is a constant.
        source_info: Whether the info of the source library
            (``env.source_info``) adds info columns.
        goal: Whether the ``goal`` info column holds the goal image.
        renames: SWM constructor arguments that stable-envs takes with
            another name.
        variation: SWM constructor arguments that set a variation leaf of
            the stable-envs environment, as ``{argument: (leaf, default)}``.
            An argument at its SWM default leaves the leaf as it is.
        settings: Attributes of the stable-envs environment that are also
            state names, such as constructor settings.
        leaf_shapes: SWM shape of the variation leaves whose stable-envs
            shape is different.
        extra_leaves: stable-envs variation leaves that the SWM env does not
            have; ``['all']`` does not record them.
        render_size: Frame size that the SWM env drew before ``World``
            resized the frames.
    """

    cls: str
    env_name: str | None
    observation_space: gym.Space
    observation: tuple[str, ...]
    info: tuple[str, ...] = ()
    names: dict[str, Any] = field(default_factory=dict)
    source_info: bool = False
    goal: bool = False
    renames: dict[str, str] = field(default_factory=dict)
    variation: dict[str, tuple[str, Any]] = field(default_factory=dict)
    settings: tuple[str, ...] = ()
    leaf_shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    extra_leaves: frozenset[str] = frozenset()
    render_size: int = 224

    def make_kwargs(self, kwargs: dict) -> tuple[dict, dict]:
        """Split SWM ``kwargs`` for stable-envs.

        ``init_value``, a ``{leaf: value}`` dict, sets the default of
        these leaves.

        Returns:
            The constructor arguments, and the ``{leaf: value}`` variation
            to install after construction.

        Raises:
            NotImplementedError: If ``render_mode`` is not ``'rgb_array'``.
        """
        out, variation = {}, dict(kwargs.get('init_value') or {})
        for key, value in kwargs.items():
            if key == 'render_mode':
                if value not in (None, 'rgb_array'):
                    raise NotImplementedError(
                        f'{self.cls} on stable-envs renders only rgb_array'
                    )
            elif key == 'init_value':
                continue
            elif key in self.variation:
                leaf, default = self.variation[key]
                if value != default:
                    variation[leaf] = int(value)
            else:
                out[self.renames.get(key, key)] = value
        return out, variation


def _cat(*parts):
    return torch.cat([p.reshape(p.shape[0], -1) for p in parts], dim=-1)


def _proprio(vector):
    return _cat(vector[:, :2], vector[:, -2:])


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


_WS = 512

RECORDS: dict[str, Record] = {
    'swm/PushT-v1': Record(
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
        source_info=True,
        goal=True,
        renames={'resolution': 'size'},
    ),
    'swm/TwoRoom-v1': Record(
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
        variation={'render_target': ('rendering.render_target', False)},
    ),
    'swm/SimplePointMaze-v0': Record(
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
        variation={'show_goal': ('rendering.show_goal', True)},
        settings=('max_walls', 'min_walls', 'wall_min_size', 'wall_max_size'),
        leaf_shapes={'agent.radius': (), 'agent.speed': (), 'goal.radius': ()},
        extra_leaves=frozenset({'rendering.show_goal'}),
        render_size=500,
    ),
    'swm/Piecewise-v0': Record(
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
        variation={'render_target': ('rendering.render_target', False)},
        settings=('grid_n',),
    ),
}


class SnvEnv(gym.Env):
    """One env of a ``swm/*`` id that runs on stable-envs.

    ``gym.make`` returns it for the ids in :data:`RECORDS`. It is a pool of
    one env, so it steps as ``World`` does. ``env.unwrapped.<name>`` reads
    ``state[0].<name>`` of the pool.

    Args:
        env_name: ``swm/*`` id with a record.
        render_mode: Only ``'rgb_array'``.
        **kwargs: SWM constructor arguments of the id, or stable-envs
            constructor arguments.
    """

    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(
        self, env_name: str, render_mode: str = 'rgb_array', **kwargs
    ):
        from stable_worldmodel.world.snv_pool import SnvPool

        self._pool = SnvPool(
            env_name, num_envs=1, render_mode=render_mode, **kwargs
        )
        self._record: Record = self._pool.record
        self.render_mode = render_mode
        self.action_space = self._pool.single_action_space
        self.observation_space = self._record.observation_space

    @property
    def variation_space(self):
        """Variation space of the stable-envs environment."""
        return self._pool.variation_space

    @property
    def state(self):
        """State router of the pool; ``state[0]`` is this env."""
        return self._pool.state

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        _, infos = self._pool.reset(seed=seed, options=options)
        return self._observation(infos), self._info(infos)

    def step(self, action):
        _, reward, terminated, truncated, infos = self._pool.step(
            np.asarray(action)[None]
        )
        return (
            self._observation(infos),
            float(reward[0]),
            bool(terminated[0]),
            bool(truncated[0]),
            self._info(infos),
        )

    def render(self):
        return self._pool.env.render()[0].cpu().numpy()

    def close(self):
        self._pool.close()

    def __getattr__(self, name: str):
        if name.startswith('_'):
            raise AttributeError(name)
        return getattr(self._pool.state[0], name)

    def _observation(self, infos):
        names = self._record.observation
        if names == ('observation',):
            return infos['observation'][0, 0].copy()
        return {k: infos[k][0, 0].copy() for k in names}

    def _info(self, infos):
        observation = self._record.observation
        keys = [k for k in self._pool.columns if k not in observation]
        keys += [k for k in infos if k.startswith('variation.')]
        if 'goal' in infos:
            keys.append('goal')
        info = {}
        for k in keys:
            value = infos[k][0, 0]
            info[k] = value.item() if value.ndim == 0 else value.copy()
        if self._record.env_name is not None:
            info['env_name'] = self._record.env_name
        return info


__all__ = ['RECORDS', 'Record', 'SnvEnv']
