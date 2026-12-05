"""``swm/*`` ids that run on one batched stable-envs environment.

``World`` steps every env of these ids with one ``stable_envs`` environment
(see :class:`stable_worldmodel.world.snv_pool.SnvPool`), and ``gym.make``
returns :class:`SnvEnv`, a single env over the same pool. Each
:class:`Record` tells how SWM settings and names map to stable-envs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import zlib

import gymnasium as gym
import numpy as np
import torch


@dataclass(frozen=True)
class Record:
    """How one ``swm/*`` id runs on stable-envs.

    Attributes:
        cls: stable-envs class name, as ``stable_envs.make`` takes it.
        env_name: Value of the ``env_name`` info column, or None if the id
            has no such column.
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
            the stable-envs environment, as ``{argument: leaf}``.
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
        arguments: SWM constructor arguments that map to stable-envs
            constructor arguments by a function. The function takes the
            value and returns stable-envs arguments; dict values merge.
        select: Function that takes the SWM constructor arguments and
            returns the id whose record applies, or None. It removes the
            arguments that it reads.
        swm_args: SWM constructor arguments that the pool keeps for itself
            and does not give to stable-envs.
        resolution: Size of the frames that ``render`` of the SWM env gave,
            resized from ``render_size``, or None for ``render_size``. The
            ``resolution`` argument changes it.
        source_names: Whether the state router reads each key of
            ``env.source_info`` as the name ``source_info.<key>``.
        step_info: State router names that the info of a ``gym.make`` env
            has after a step only. Their values are NumPy scalars.
        swm_variation: Class of the SWM variation leaves of the id, or None
            for the stable-envs leaves. See :class:`FetchVariation`.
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
    variation: dict[str, str] = field(default_factory=dict)
    render_size: int = 224
    env_ids: dict[str, dict] = field(default_factory=dict)
    colors: dict[str, tuple] = field(default_factory=dict)
    arguments: dict[str, Any] = field(default_factory=dict)
    select: Any = None
    swm_args: tuple[str, ...] = ()
    resolution: int | None = None
    source_names: bool = False
    step_info: tuple[str, ...] = ()
    swm_variation: Any = None

    def make_kwargs(self, kwargs: dict) -> tuple[dict, dict, dict]:
        """Split SWM ``kwargs`` for stable-envs.

        Returns:
            The constructor arguments, the ``{leaf: value}`` variation to
            install after construction, and the ``swm_args``.

        Raises:
            NotImplementedError: If ``render_mode`` is not ``'rgb_array'``.
            ValueError: If ``env_id`` is not one of ``env_ids``.
        """
        out, variation, own = {}, {}, {}
        for key, value in kwargs.items():
            if key in self.swm_args:
                own[key] = value
            elif key in self.arguments:
                for name, mapped in self.arguments[key](value).items():
                    if isinstance(mapped, dict):
                        mapped = {**out.get(name, {}), **mapped}
                    out[name] = mapped
            elif key == 'render_mode':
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
            else:
                out[self.renames.get(key, key)] = value
        return out, variation, own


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

FETCH_DEFAULT_VARIATIONS = (
    'table.color',
    'object.color',
    'light.intensity',
    'background.color',
    'camera.angle_delta',
)
_FETCH_TASKS = ('Reach', 'Push', 'Slide', 'PickAndPlace')
# Diffuse light of ``light0`` in the Gymnasium-Robotics Fetch models.
_FETCH_LIGHT0 = 0.8


def _fetch_space(has_object: bool, mass: float):
    """SWM variation space of a Fetch id, as the SWM Fetch wrapper had it."""
    from stable_worldmodel import spaces as swm_spaces

    def box(low, high, init, shape=None):
        return swm_spaces.Box(
            low=low,
            high=high,
            shape=shape,
            dtype=np.float64,
            init_value=np.array(init, dtype=np.float64),
        )

    def group(**leaves):
        return swm_spaces.Dict(leaves)

    space = {
        'table': group(color=box(0.0, 1.0, [0.3, 0.3, 0.3], (3,))),
        'object': group(color=box(0.0, 1.0, [0.8, 0.1, 0.1], (3,))),
        'background': group(color=box(0.0, 1.0, [0.1, 0.1, 0.1], (3,))),
        'light': group(intensity=box(0.0, 1.0, [0.7], (1,))),
        'camera': group(angle_delta=box(-10.0, 10.0, [[0.0, 0.0]], (1, 2))),
        'agent': group(
            start_position=box(
                np.array([1.25, 0.6]), np.array([1.45, 0.9]), [1.3418, 0.7491]
            )
        ),
        'goal': group(
            start_position=box(
                np.array([1.15, 0.6, 0.4247]),
                np.array([1.45, 0.9, 0.4247]),
                [1.3, 0.74, 0.4247],
            )
        ),
        'rendering': group(
            transparent_arm=swm_spaces.Discrete(2, init_value=0)
        ),
    }
    if has_object:
        space['block'] = group(
            start_position=box(
                np.array([1.15, 0.6]), np.array([1.45, 0.9]), [1.3, 0.74]
            ),
            angle=box(-np.pi, np.pi, [0.0], (1,)),
            mass=box(0.01, 50.0, [mass], (1,)),
        )
    return swm_spaces.Dict(space)


class FetchVariation:
    """SWM variation leaves of a Fetch id.

    The leaves have the names, bounds and defaults of the SWM Fetch
    wrapper. stable-envs takes these names as reset options and draws them
    with the rules of that wrapper. A reset whose options name no leaf
    samples :data:`FETCH_DEFAULT_VARIATIONS`. Each ``init_value`` leaf that a
    reset does not sample or set is given to stable-envs as a value of
    that reset. The value of each leaf is read back from the State and
    the stable-envs leaves. ``object.color`` of Reach, which has no object,
    is kept by SWM.

    Args:
        pool: The pool of the id.
        init_value: ``{leaf: value}`` defaults of the SWM leaves.
    """

    def __init__(self, pool, init_value: dict | None = None):
        self.pool = pool
        names = set(pool.env.variation_names)
        self.has_object = 'block.mass' in names
        mass = 0.0
        if self.has_object:
            mass = float(
                pool.env.variation_space['block']['mass'].init_value[0]
            )
        self.space = _fetch_space(self.has_object, mass)
        self.init = dict(init_value or {})
        if self.init:
            self.space.set_init_value(self.init)
        self.local = {}
        if not self.has_object:
            leaf = self.space['object']['color']
            self.local['object.color'] = np.tile(
                leaf.init_value, (pool.num_envs, 1)
            )

    def leaves(self) -> list[str]:
        return self.space.names()

    def _leaf(self, name):
        node = self.space
        for part in name.split('.'):
            node = node[part]
        return node

    def options(self, options, rows, seeds, given):
        """Reset options for stable-envs, and the SWM-kept leaves to set."""
        out = dict(options or {})
        names = out.get('variation', FETCH_DEFAULT_VARIATIONS)
        sampled = self.pool._watched(names)
        unknown = [n for n in sampled if n not in self.leaves()]
        if unknown:
            raise ValueError(f'unknown Fetch variation leaves: {unknown}')
        values = dict(out.get('variation_values', {}))
        for key, value in self.init.items():
            if key not in sampled and key not in values:
                values[key] = value
        idx = np.flatnonzero(rows)
        local = {}
        for name, current in self.local.items():
            leaf = self._leaf(name)
            new = current.copy()
            new[idx] = leaf.init_value
            if name in sampled:
                tag = zlib.crc32(name.encode())
                for i in idx:
                    rng = (
                        np.random.default_rng((int(seeds[i]), tag))
                        if given[i]
                        else self.pool._rng
                    )
                    new[i] = rng.uniform(leaf.low, leaf.high)
            if name in values:
                value = np.asarray(values.pop(name), np.float64)
                value = value.reshape(-1, *leaf.shape)
                many = len(value) == len(new) > 1
                new[idx] = value[idx] if many else value[0]
            local[name] = new
        out['variation'] = [n for n in sampled if n not in self.local]
        if values:
            out['variation_values'] = values
        else:
            out.pop('variation_values', None)
        return out, local

    def commit(self, local):
        self.local.update(local)

    def values(self) -> dict[str, np.ndarray]:
        """``{SWM leaf: (num_envs, ...)}`` values of each env."""
        state = self.pool.state
        snv = self.pool._variation
        b = self.pool.num_envs
        read = {
            'table.color': snv['table.color'],
            'background.color': snv['sky.color'],
            'light.intensity': snv['light.diffuse'].double() * _FETCH_LIGHT0,
            'camera.angle_delta': state['task.camera_angle_delta'],
            'agent.start_position': state['task.initial_gripper_xpos'][:, :2],
            'goal.start_position': state['goal'],
            'rendering.transparent_arm': snv['rendering.transparent_arm'],
        }
        if self.has_object:
            read['object.color'] = snv['object.color']
            read['block.start_position'] = state[
                'task.initial_object_position'
            ][:, :2]
            read['block.angle'] = state['task.initial_object_angle']
            read['block.mass'] = snv['block.mass']
        read.update(self.local)
        out = {}
        for name, value in read.items():
            leaf = self._leaf(name)
            if torch.is_tensor(value):
                value = value.detach().cpu().numpy()
            out[name] = (
                np.asarray(value).reshape(b, *leaf.shape).astype(leaf.dtype)
            )
        return out

    def sync(self, values, row: int = 0):
        """Set the value of each SWM leaf to the value of env ``row``."""
        for name in self.leaves():
            leaf = self._leaf(name)
            value = values[name][row]
            if hasattr(leaf, 'low'):
                value = np.clip(value, leaf.low, leaf.high).astype(leaf.dtype)
            else:
                value = int(value)
            leaf.set_value(value)


def _fetch_record(task: str, dense: bool, flat: bool) -> Record:
    """Record of the Fetch task with the dense or sparse reward and a flat
    or dict observation."""
    reward = 'Dense' if dense else ''
    cls = f'Fetch{task}{reward or ("" if flat else "Dict")}'
    n = 10 if task == 'Reach' else 25
    goal = gym.spaces.Box(-np.inf, np.inf, (3,), np.float64)
    names = {
        'proprio': 'source_info.observation',
        'goal_state': 'source_info.desired_goal',
        'state': lambda s: _cat(
            s['source_info.observation'], s['source_info.desired_goal']
        ).float(),
        'is_success': 'source_info.is_success',
    }
    if flat:
        space = gym.spaces.Box(-np.inf, np.inf, (n + 3,), np.float32)
        observation = ('observation',)
        names['observation'] = 'state'
    else:
        space = gym.spaces.Dict(
            {
                'observation': gym.spaces.Box(
                    -np.inf, np.inf, (n,), np.float64
                ),
                'achieved_goal': goal,
                'desired_goal': goal,
            }
        )
        observation = ('observation', 'achieved_goal', 'desired_goal')
        for key in observation:
            names[key] = f'source_info.{key}'
    return Record(
        cls=cls,
        env_name=f'Fetch{task}{reward}-v4',
        observation_space=space,
        observation=observation,
        info=('proprio', 'state', 'goal_state'),
        names=names,
        render_size=480,
        resolution=224,
        swm_args=('init_value', 'resolution'),
        select=_fetch_select,
        source_names=True,
        step_info=('is_success',),
        swm_variation=FetchVariation,
    )


def _fetch_select(swm_id: str, kwargs: dict) -> Record | None:
    """Record for the ``env_id`` and ``flatten`` arguments of a Fetch id."""
    if 'env_id' not in kwargs and 'flatten' not in kwargs:
        return None
    record = RECORDS[swm_id]
    env_id = kwargs.pop('env_id', record.env_name)
    flat = kwargs.pop('flatten', record.observation == ('observation',))
    for task in _FETCH_TASKS:
        for dense in (False, True):
            name = f'Fetch{task}{"Dense" if dense else ""}-v4'
            if env_id == name:
                return _fetch_record(task, dense, bool(flat))
    raise ValueError(
        f'Fetch on stable-envs takes env_id FetchReach-v4, FetchPush-v4, '
        f'FetchSlide-v4, FetchPickAndPlace-v4 or their Dense-v4 ids, got '
        f'{env_id!r}'
    )


def _fetch_records() -> dict[str, Record]:
    out = {}
    for task in _FETCH_TASKS:
        out[f'swm/Fetch{task}-v3'] = _fetch_record(task, False, True)
        out[f'swm/Fetch{task}Dense-v3'] = _fetch_record(task, True, True)
        out[f'swm/Fetch{task}Dict-v3'] = _fetch_record(task, False, False)
    return out


def _simulator(name):
    return lambda value: {'simulator_config': {name: value}}


def _angle_representation(value):
    if value != 'quaternion':
        raise ValueError(
            'PyFlytRocketLanding on stable-envs takes only '
            f"angle_representation='quaternion', got {value!r}"
        )
    return {}


def _render_resolution(value):
    height, width = (int(v) for v in value)
    if height != width:
        raise ValueError(
            'PyFlytRocketLanding on stable-envs draws square frames; '
            f'render_resolution must be (n, n), got {tuple(value)}'
        )
    return {'size': height}


_ROCKET = Record(
    cls='PyFlytRocketLanding',
    env_name=None,
    observation_space=gym.spaces.Box(
        low=np.array([-np.inf] * 29 + [0.0]),
        high=np.array([np.inf] * 29 + [1.0]),
        dtype=np.float64,
    ),
    observation=('observation',),
    names={'observation': 'current.wrapper.state'},
    source_info=True,
    goal=True,
    render_size=480,
    arguments={
        **{
            name: _simulator(name)
            for name in (
                'sparse_reward',
                'ceiling',
                'max_displacement',
                'max_duration_seconds',
                'agent_hz',
            )
        },
        'angle_representation': _angle_representation,
        'render_resolution': _render_resolution,
    },
)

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
    **_fetch_records(),
    'swm/PFRocketLanding-v0': _ROCKET,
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
        if self._pool._swm is not None:
            self._pool._swm.sync(self._pool.variation_values())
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
            self._info(infos, step=True),
        )

    def render(self):
        frame = self._pool.env.render()[:1]
        size = self._pool.resolution
        if size is not None and frame.shape[1] != size:
            from torchvision.transforms.v2.functional import resize

            chw = frame.permute(0, 3, 1, 2)
            frame = resize(chw, [size, size], antialias=True)
            frame = frame.permute(0, 2, 3, 1)
        return frame[0].cpu().numpy()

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

    def _info(self, infos, step=False):
        observation = self._record.observation
        keys = [k for k in self._pool.columns if k not in observation]
        keys += [k for k in infos if k.startswith('variation.')]
        if 'goal' in infos:
            keys.append('goal')
        info = {}
        for k in keys:
            value = infos[k][0, 0]
            info[k] = value.item() if value.ndim == 0 else value.copy()
        if self._pool.env_name is not None:
            info['env_name'] = self._pool.env_name
        if step:
            for name in self._record.step_info:
                value = self._pool.state[name][0]
                info[name] = value.detach().cpu().numpy()[()]
        return info


__all__ = ['RECORDS', 'Record', 'SnvEnv']
