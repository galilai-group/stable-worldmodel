"""``swm/*`` ids that run on one batched stable-envs environment.

``World`` steps every env of these ids with one ``stable_envs`` environment
(see :class:`stable_worldmodel.world.snv_pool.SnvPool`), and ``gym.make``
returns :class:`SnvEnv`, a single env over the same pool. Each
:class:`Record` tells how SWM settings and names map to stable-envs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.envs.quantizer import PolarQuantizer


@dataclass(frozen=True)
class Record:
    """How one ``swm/*`` id runs on stable-envs.

    Attributes:
        cls: stable-envs class name, as ``stable_envs.make`` takes it.
        env_name: Value of the ``env_name`` info column.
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
            (``env.source_info``) adds info columns. A name of
            ``observation`` or ``info`` that the source info has is read
            from it.
        source_drop: Keys of the source info that are not info columns.
        source_columns: Whether the other keys of the source info are
            ``World`` info columns. If False, only the ``gym.make`` env
            gives them, as in old SWM, where ``World`` kept only the info
            keys of the reset.
        info_arrays: Whether the ``gym.make`` env gives scalar info values
            as 0-d arrays, not Python numbers, as the old env did.
        goal: Whether the ``goal`` info column holds the goal image.
        renames: SWM constructor arguments that stable-envs takes with
            another name.
        variation: SWM constructor arguments that set a variation leaf of
            the stable-envs environment, as ``{argument: leaf}``.
        convert: SWM constructor arguments that map onto stable-envs by a
            function. The function takes the value and returns the
            stable-envs constructor arguments and the ``{leaf: value}``
            variation that it sets, or raises if stable-envs cannot do it.
        render_size: Frame size that the SWM env drew before ``World``
            resized the frames.
        env_ids: Values of the SWM ``env_id`` argument, each with the
            stable-envs constructor arguments that give that Gymnasium id.
            Empty if the id takes no ``env_id``.
        colors: SWM colour leaves that SWM samples, as ``{leaf: (stable-envs
            leaves, low, high, default)}``. An SWM value is an RGB float in
            ``[0, 1]``; each stable-envs leaf gets it as uint8. If not empty,
            the SWM variation space has a ``physics`` group with the
            stable-envs ``physics.*`` leaves and these leaves.
    """

    cls: str
    env_name: str
    observation_space: gym.Space
    observation: tuple[str, ...]
    info: tuple[str, ...] = ()
    names: dict[str, Any] = field(default_factory=dict)
    source_info: bool = False
    source_drop: tuple[str, ...] = ()
    source_columns: bool = True
    info_arrays: bool = False
    goal: bool = False
    renames: dict[str, str] = field(default_factory=dict)
    variation: dict[str, str] = field(default_factory=dict)
    convert: dict[str, Callable[[Any], tuple[dict, dict]]] = field(
        default_factory=dict
    )
    render_size: int = 224
    env_ids: dict[str, dict] = field(default_factory=dict)
    colors: dict[str, tuple] = field(default_factory=dict)

    def make_kwargs(self, kwargs: dict) -> tuple[dict, dict]:
        """Split SWM ``kwargs`` for stable-envs.

        Returns:
            The constructor arguments, and the ``{leaf: value}`` variation
            to install after construction.

        Raises:
            NotImplementedError: If ``render_mode`` is not ``'rgb_array'``,
                or stable-envs cannot do the value of a ``convert``
                argument.
            ValueError: If ``env_id`` is not one of ``env_ids``.
        """
        out, variation = {}, {}
        for key, value in kwargs.items():
            if key == 'render_mode':
                if value not in (None, 'rgb_array'):
                    raise NotImplementedError(
                        f'{self.cls} on stable-envs renders only rgb_array'
                    )
            elif key == 'env_id' and self.env_ids:
                if value not in self.env_ids:
                    raise ValueError(
                        f'{self.cls} on stable-envs takes env_id in '
                        f'{sorted(self.env_ids)}, got {value!r}'
                    )
                out.update(self.env_ids[value])
            elif key in self.variation:
                variation[self.variation[key]] = int(value)
            elif key in self.convert:
                more, leaves = self.convert[key](value)
                out.update(more)
                variation.update(leaves)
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


def _host(s, *names):
    """``(num_envs, len(names))`` float64 array of State fields."""
    return np.concatenate(
        [s[n].detach().cpu().numpy().reshape(-1, 1) for n in names], axis=1
    )


def _cartpole_obs(s):
    return _host(s, 'x', 'x_dot', 'theta', 'theta_dot').astype(np.float32)


def _pendulum_obs(s):
    theta, speed = _host(s, 'theta', 'theta_dot').T
    return np.stack([np.cos(theta), np.sin(theta), speed], 1).astype(
        np.float32
    )


def _acrobot_obs(s):
    t1, t2, d1, d2 = _host(s, 'theta1', 'theta2', 'dtheta1', 'dtheta2').T
    return np.stack(
        [np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2), d1, d2], 1
    ).astype(np.float32)


def _mountain_car_obs(s):
    return _host(s, 'position', 'velocity').astype(np.float32)


def _box(high, low=None):
    high = np.asarray(high, dtype=np.float32)
    low = -high if low is None else np.asarray(low, dtype=np.float32)
    return gym.spaces.Box(low=low, high=high, dtype=np.float32)


def _classic(cls, env_name, observation_space, observe, colors, size, **kw):
    return Record(
        cls=cls,
        env_name=env_name,
        observation_space=observation_space,
        observation=('observation',),
        info=('state',),
        names={'observation': observe, 'state': 'observation'},
        render_size=size,
        env_ids={env_name: {}, **kw.pop('env_ids', {})},
        colors=colors,
        **kw,
    )


def _rgb(*values):
    return tuple(v / 255 for v in values)


_THETA = 12 * 2 * np.pi / 360
_BG = (('background.color',), 0.6, 1.0, (1.0, 1.0, 1.0))
_MOUNTAIN_CAR_COLORS = {
    'visuals.bg': _BG,
    'visuals.fg': (
        ('car.color', 'terrain.color', 'flag.pole_color'),
        0.0,
        0.4,
        (0.0, 0.0, 0.0),
    ),
}
_MOUNTAIN_CAR_SPACE = _box([0.6, 0.07], [-1.2, -0.07])

_WS = 512


def _default_only(name, default):
    """Convert of an SWM argument that stable-envs has only at ``default``."""

    def convert(value):
        if value is default or (default is not None and value == default):
            return {}, {}
        raise NotImplementedError(
            f'{name}={value!r}: PushT on stable-envs takes only '
            f'{name}={default!r}'
        )

    return convert


def _init_value(value):
    return {}, dict(value or {})


def _quantizer(value):
    if value is None or (
        isinstance(value, PolarQuantizer)
        and (value.num_bins_radial, value.num_bins_angular) == (16, 16)
        and value.max_action_distance == 1.0
    ):
        return {}, {}
    raise NotImplementedError(
        'PushT-Discrete on stable-envs has fixed polar bins: '
        'PolarQuantizer(16, 16, max_action_distance=1.0)'
    )


_PUSHT_CONVERT = {
    'block_cog': _default_only('block_cog', None),
    'damping': _default_only('damping', None),
    'relative': _default_only('relative', True),
    'init_value': _init_value,
}


def _pusht(cls, names=None, convert=None):
    return Record(
        cls=cls,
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
            **(names or {}),
        },
        source_info=True,
        goal=True,
        renames={'resolution': 'size'},
        convert={**_PUSHT_CONVERT, **(convert or {})},
    )


def _jax_backend(value):
    """The stable-envs device of the JAX ``backend`` of old SWM Craftax."""
    if value is None:
        return {}, {}
    device = {'cpu': 'cpu', 'gpu': 'cuda', 'cuda': 'cuda'}.get(value)
    if device is None:
        raise NotImplementedError(
            f'Craftax on stable-envs runs on cpu or cuda, not {value!r}'
        )
    return {'device': device}, {}


def _craftax(cls, shape, env_name, render_size=None):
    return Record(
        cls=cls,
        env_name=env_name,
        observation_space=gym.spaces.Box(
            low=0.0, high=1.0, shape=shape, dtype=np.float32
        ),
        observation=('observation',),
        source_info=True,
        source_drop=('achievements',),
        source_columns=False,
        info_arrays=True,
        render_size=render_size or shape[0],
        convert={'backend': _jax_backend},
    )


RECORDS: dict[str, Record] = {
    'swm/PushT-v1': _pusht('PushT'),
    'swm/PushT-Discrete-v1': _pusht(
        'PushTDiscrete',
        names={'quantizer': PolarQuantizer(16, 16, max_action_distance=1.0)},
        convert={'quantizer': _quantizer},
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
        variation={'render_target': 'rendering.render_target'},
    ),
    'swm/CartPoleControl-v1': _classic(
        'CartPole',
        'CartPole-v1',
        _box([4.8, np.inf, _THETA * 2, np.inf]),
        _cartpole_obs,
        {
            'visuals.bg': _BG,
            'visuals.cart': (
                ('cart.color', 'track.color'),
                0.0,
                0.4,
                (0.0, 0.0, 0.0),
            ),
            'visuals.pole': (
                ('pole.color',),
                0.0,
                1.0,
                _rgb(202, 152, 101),
            ),
            'visuals.axle': (
                ('axle.color',),
                0.0,
                1.0,
                _rgb(129, 132, 203),
            ),
        },
        600,
        env_ids={'CartPole-v0': {'max_episode_steps': 200}},
    ),
    'swm/MountainCarControl-v0': _classic(
        'MountainCar',
        'MountainCar-v0',
        _MOUNTAIN_CAR_SPACE,
        _mountain_car_obs,
        _MOUNTAIN_CAR_COLORS,
        600,
    ),
    'swm/MountainCarContinuousControl-v0': _classic(
        'MountainCarContinuous',
        'MountainCarContinuous-v0',
        _MOUNTAIN_CAR_SPACE,
        _mountain_car_obs,
        _MOUNTAIN_CAR_COLORS,
        600,
    ),
    'swm/AcrobotControl-v1': _classic(
        'Acrobot',
        'Acrobot-v1',
        _box([1, 1, 1, 1, 4 * np.pi, 9 * np.pi]),
        _acrobot_obs,
        {
            'visuals.bg': _BG,
            'visuals.line': (('ground.color',), 0.0, 0.4, (0.0, 0.0, 0.0)),
            'visuals.link': (('link.color',), 0.0, 1.0, _rgb(0, 204, 204)),
            'visuals.joint': (('joint.color',), 0.0, 1.0, _rgb(204, 204, 0)),
        },
        500,
    ),
    'swm/PendulumControl-v1': _classic(
        'Pendulum',
        'Pendulum-v1',
        _box([1.0, 1.0, 8.0]),
        _pendulum_obs,
        {
            'visuals.bg': _BG,
            'visuals.rod': (('rod.color',), 0.0, 1.0, _rgb(204, 77, 77)),
            'visuals.hub': (
                ('axle.color', 'arrow.color'),
                0.0,
                0.4,
                (0.0, 0.0, 0.0),
            ),
        },
        500,
    ),
    'swm/CraftaxPixels-v1': _craftax(
        'CraftaxPixels', (130, 110, 3), 'CraftaxPixelsWrapper'
    ),
    'swm/CraftaxSymbolic-v1': _craftax(
        'CraftaxSymbolic', (8268,), 'CraftaxSymbolicWrapper', render_size=130
    ),
    'swm/CraftaxClassicPixels-v1': _craftax(
        'CraftaxClassicPixels', (63, 63, 3), 'CraftaxClassicPixelsWrapper'
    ),
    'swm/CraftaxClassicSymbolic-v1': _craftax(
        'CraftaxClassicSymbolic',
        (1345,),
        'CraftaxClassicSymbolicWrapper',
        render_size=63,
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
        _, _, terminated, truncated, infos = self._pool.step(
            np.asarray(action)[None]
        )
        return (
            self._observation(infos),
            float(infos['reward'][0, 0]),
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
            value = np.asarray(infos[k][0, 0])
            scalar = value.ndim == 0 and not self._record.info_arrays
            info[k] = value.item() if scalar else value.copy()
        if not self._record.source_columns:
            for k, v in self._pool.source_values().items():
                if k not in observation:
                    info[k] = np.array(v[0])
        info['env_name'] = self._pool.env_name
        return info


__all__ = ['RECORDS', 'Record', 'SnvEnv']
