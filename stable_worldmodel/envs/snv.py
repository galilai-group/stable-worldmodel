"""``swm/*`` ids that run on one batched stable-envs environment.

``World`` steps every env of these ids with one ``stable_envs`` environment
(see :class:`stable_worldmodel.world.snv_pool.SnvPool`), and ``gym.make``
returns :class:`SnvEnv`, a single env over the same pool. Each
:class:`Record` tells how SWM settings and names map to stable-envs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import gymnasium as gym
import numpy as np
import torch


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
        specialize: Callable ``(record, kwargs) -> (record, kwargs,
            variation)`` that adapts the record to the SWM constructor
            arguments of one env, before ``make_kwargs`` reads the rest.
            ``variation`` holds stable-envs leaf values to install.
        defaults: stable-envs constructor arguments that the pool passes
            if the caller does not.
        leaves: SWM variation leaves, as ``{SWM leaf: stable-envs leaf}``.
            If not empty, the SWM variation space has these leaves only,
            with the SWM names.
        leaf_defaults: SWM defaults of ``leaves`` that differ from the
            stable-envs defaults; the pool installs them.
        pinned: SWM leaves that the SWM env reads at every reset. A reset
            that does not sample or set one passes its default value.
        pixel_observation: Whether the observation is the frame at
            ``render_size``.
        target_frame: Whether the ``target`` info column holds the goal
            frame at ``render_size`` (zeros for rows without a goal).
        source_map: Callable that maps ``{name: array}`` of
            ``env.source_info`` to the info columns.
        step_info: Step outputs that replace the info column of the same
            name after a step.
        gym_step_info: ``source_info`` names that only the step info of
            ``gym.make`` has.
        state_option: Callable ``(pool, state, options) -> options`` that
            maps the SWM ``state`` reset option (``qpos`` then ``qvel``).
        after_reset: Callable ``(pool, options, rows)`` that the pool calls
            after the stable-envs reset, or None.
        legacy: Names that ``pool.envs[i].unwrapped`` has besides the
            state, as ``{name: callable(pool, index)}``.
        info_types: Types of ``gym.make`` info values that differ from the
            default (a Python scalar, a NumPy string or an array).
    """

    cls: str
    env_name: str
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
    specialize: Callable | None = None
    defaults: dict[str, Any] = field(default_factory=dict)
    leaves: dict[str, str] = field(default_factory=dict)
    leaf_defaults: dict[str, Any] = field(default_factory=dict)
    pinned: tuple[str, ...] = ()
    pixel_observation: bool = False
    target_frame: bool = False
    source_map: Callable | None = None
    step_info: tuple[str, ...] = ()
    gym_step_info: tuple[str, ...] = ()
    state_option: Callable | None = None
    after_reset: Callable | None = None
    legacy: dict[str, Callable] = field(default_factory=dict)
    info_types: dict[str, type] = field(default_factory=dict)

    def resolve(self, kwargs: dict) -> tuple[Record, dict, dict]:
        """The record for SWM ``kwargs``, its constructor arguments and
        the variation to install after construction."""
        record, kwargs, variation = self, dict(kwargs), {}
        if self.specialize is not None:
            record, kwargs, variation = self.specialize(self, kwargs)
        out, more = record.make_kwargs(kwargs)
        for key, value in record.defaults.items():
            out.setdefault(key, value)
        return record, out, {**variation, **more}

    def make_kwargs(self, kwargs: dict) -> tuple[dict, dict]:
        """Split SWM ``kwargs`` for stable-envs.

        Returns:
            The constructor arguments, and the ``{leaf: value}`` variation
            to install after construction.

        Raises:
            NotImplementedError: If ``render_mode`` is not ``'rgb_array'``.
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

# OGBench's action range and Cube/Scene arm sampling bounds; SWM's experts
# read them from the env.
OGB_ACTION_HIGH = np.array([0.05, 0.05, 0.05, 0.3, 1.0])
OGB_ARM_BOUNDS = {
    'Cube': np.array([[0.25, -0.35, 0.20], [0.6, 0.35, 0.35]]),
    'Scene': np.array([[0.25, -0.2, 0.20], [0.6, 0.2, 0.35]]),
}
_OGB_TARGET_TASKS = np.array(['cube', 'button', 'drawer', 'window'], object)
_OGB_STATE_DIM = {'Cube': 28, 'Scene': 40}
_OGB_NQ = {'Cube': 21, 'Scene': 25}
_OGB_INFO_TYPES = {
    'Cube': {'privileged/target_block': np.int64},
    'Scene': {
        'privileged/button_0_state': np.int64,
        'privileged/button_1_state': np.int64,
        'privileged/target_button_state': np.int64,
    },
}
_OGB_LEAVES = (
    'agent.color',
    'agent.ee_start_position',
    'camera.angle_delta',
    'cube.color',
    'cube.goal_position',
    'cube.goal_yaw',
    'cube.size',
    'cube.start_position',
    'cube.start_yaw',
    'floor.color',
    'light.intensity',
)


def ogb_normalize_action(action):
    """OGBench's ``normalize_action``: an absolute action to ``[-1, 1]``."""
    low, high = -OGB_ACTION_HIGH, OGB_ACTION_HIGH
    return np.clip(2 * (action - low) / (high - low) - 1, -1, 1)


def _square(record, kwargs):
    """The render size of the SWM ``height`` and ``width`` arguments."""
    height = kwargs.pop('height', record.render_size)
    width = kwargs.pop('width', record.render_size)
    if height != width:
        raise NotImplementedError(
            f'{record.cls} on stable-envs draws square frames only; got '
            f'height={height}, width={width}'
        )
    return int(height)


def _ob_type(record, kwargs):
    ob_type = kwargs.pop('ob_type', 'states')
    if ob_type not in ('states', 'pixels'):
        raise ValueError(
            f"ob_type must be 'states' or 'pixels', got {ob_type!r}"
        )
    return ob_type


def _pixel_space(size):
    return gym.spaces.Box(0, 255, (size, size, 3), np.uint8)


def _state_space(dim):
    return gym.spaces.Box(-np.inf, np.inf, (dim,), np.float64)


def _manipulation(record, kwargs):
    cell = record.env_name
    env_type = kwargs.pop('env_type', 'single' if cell == 'Cube' else 'scene')
    if env_type != ('single' if cell == 'Cube' else 'scene'):
        raise NotImplementedError(
            f'swm/OGB{cell}-v0 on stable-envs supports one cube only; '
            f'env_type={env_type!r} is not supported yet'
        )
    if kwargs.pop('multiview', False):
        raise NotImplementedError(
            f'swm/OGB{cell}-v0 on stable-envs draws one camera; '
            'multiview=True is not supported yet'
        )
    size = _square(record, kwargs)
    pixels = _ob_type(record, kwargs) == 'pixels'
    transparent = kwargs.pop('pixel_transparent_arm', True)
    visualize = kwargs.pop('visualize_info', True)
    variation = {
        'agent.opacity': [0.0 if pixels and transparent else 1.0],
        'target.opacity': [1.0 if visualize else 0.0],
    }
    timestep = kwargs.get('control_timestep', 0.05)
    legacy = {
        '_env_type': lambda pool, i: env_type,
        '_arm_sampling_bounds': lambda pool, i: OGB_ARM_BOUNDS[cell].copy(),
        '_control_timestep': lambda pool, i: timestep,
        'normalize_action': lambda pool, i: ogb_normalize_action,
        'set_new_target': _legacy_set_new_target,
    }
    space = (
        _pixel_space(size) if pixels else _state_space(_OGB_STATE_DIM[cell])
    )
    record = replace(
        record,
        render_size=size,
        observation_space=space,
        pixel_observation=pixels,
        target_frame=pixels,
        legacy=legacy,
    )
    return record, kwargs, variation


def _legacy_set_new_target(pool, index):
    def set_new_target(return_info=True, p_stack=0.5):
        # One cube cannot stack, so p_stack has no effect.
        cols = pool.set_task([index])
        if not return_info:
            return None
        info = {k: v[index] for k, v in cols.items()}
        info['env_name'] = pool.env_name
        return info['observation'].copy(), info

    return set_new_target


def _manipulation_info(record, info):
    goal = info.pop('goal')
    if record.pixel_observation:
        info.pop('observation')
    else:
        info['target'] = np.nan_to_num(goal, nan=0.0)
    if 'privileged/target_task' in info:
        task = info['privileged/target_task'].astype(np.int64)
        names = _OGB_TARGET_TASKS[task]
        if record.env_name == 'Scene':
            # SWM's Scene drew the task with NumPy, which gives np.str_.
            names = np.array([np.str_(n) for n in names], object)
        info['privileged/target_task'] = names
    return info


def _manipulation_state(pool, state, options):
    cell = pool.record.env_name
    nq = _OGB_NQ[cell]
    if state.ndim != 1:
        raise ValueError('the state reset option must be a 1D array')
    if cell == 'Scene' and 'button_states' not in options:
        raise ValueError(
            'swm/OGBScene-v0: the state reset option needs the button_states '
            "option too, as OGBench's set_state takes the button states"
        )
    out = dict(options, qpos=state[:nq], qvel=state[nq:])
    return out, None


def _ogb_manipulation(cell, defaults):
    return Record(
        cls=f'OGB{cell}',
        env_name=cell,
        observation_space=_state_space(_OGB_STATE_DIM[cell]),
        observation=('observation',),
        source_info=True,
        source_map=_manipulation_info,
        step_info=('success',),
        render_size=224 if cell == 'Cube' else 200,
        specialize=_manipulation,
        leaves=dict(
            zip(
                _OGB_LEAVES + (('lock_color',) if cell == 'Scene' else ()),
                _OGB_LEAVES + (('lock_color',) if cell == 'Scene' else ()),
            )
        ),
        leaf_defaults=defaults,
        pinned=('agent.ee_start_position',),
        state_option=_manipulation_state,
        info_types=_OGB_INFO_TYPES[cell],
    )


_MAZE_QPOS = {
    'point': (('root/position', 2),),
    'ant': (
        ('root/position', 3),
        ('root/orientation', 4),
        ('joints/position', 8),
    ),
    'humanoid': (
        ('root/position', 3),
        ('root/orientation', 4),
        ('joints/position', 21),
    ),
}
_MAZE_QVEL = {
    'point': (('root/velocity', 2),),
    'ant': (('root/velocity', 6), ('joints/velocity', 8)),
    'humanoid': (('root/velocity', 6), ('joints/velocity', 21)),
}
_MAZE_STATE_DIM = {'point': 2, 'ant': 29, 'humanoid': 69}
_MAZE_SIZES = ('medium', 'large', 'giant', 'teleport')


def _maze(record, kwargs):
    loco = kwargs.pop('loco_env_type', 'point')
    kind = kwargs.pop('maze_env_type', 'maze')
    maze = kwargs.pop('maze_type', 'large')
    if kind == 'ball':
        raise NotImplementedError(
            "swm/OGBMaze-v0 on stable-envs does not have OGBench's ball maze "
            "(maze_env_type='ball') yet"
        )
    if kind != 'maze':
        raise ValueError(f"maze_env_type must be 'maze', got {kind!r}")
    if maze == 'arena':
        raise NotImplementedError(
            "swm/OGBMaze-v0 on stable-envs does not have OGBench's arena maze "
            "(maze_type='arena') yet"
        )
    if loco not in _MAZE_QPOS:
        raise ValueError(
            f'loco_env_type must be one of {sorted(_MAZE_QPOS)}, got {loco!r}'
        )
    if maze not in _MAZE_SIZES:
        raise ValueError(
            f'maze_type must be one of {_MAZE_SIZES}, got {maze!r}'
        )
    if (loco, maze) == ('humanoid', 'teleport'):
        raise NotImplementedError(
            'swm/OGBMaze-v0 on stable-envs does not have the humanoid '
            'teleport maze yet'
        )
    size = _square(record, kwargs)
    ob_type = _ob_type(record, kwargs)
    kwargs['ob_type'] = ob_type
    pixels = ob_type == 'pixels'
    space = (
        _pixel_space(size) if pixels else _state_space(_MAZE_STATE_DIM[loco])
    )
    record = replace(
        record,
        cls=f'{loco.capitalize()}Maze{maze.capitalize()}Navigate',
        env_name=f'{loco.capitalize()}Maze',
        render_size=size,
        observation_space=space,
        pixel_observation=pixels,
        state_option=_maze_state(loco),
    )
    return record, kwargs, {}


def _maze_state(loco):
    def option(pool, state, options):
        import stable_envs as snv

        fields = _MAZE_QPOS[loco] + _MAZE_QVEL[loco]
        width = sum(n for _, n in fields)
        if state.shape != (width,):
            raise ValueError(
                f'the state reset option must have shape ({width},)'
            )

        def after(current, rows):
            current = current.clone()
            start = 0
            for name, n in fields:
                value = snv.get_field(current, name)
                row = torch.as_tensor(
                    state[start : start + n], dtype=value.dtype
                )
                value[torch.as_tensor(rows)] = row.to(value.device)
                snv.set_field(current, name, value)
                start += n
            pool.env.set_state(current)
            return pool.env.get_state()

        return options, after

    return option


def _maze_info(record, info):
    return {'observation': info['observation']}


_MAZE_LEAVES = {
    'agent.color': 'agent.color',
    'floor.color': 'floor.color',
    'floor.pixel_encoding': 'floor.pixel_encoding',
    'light.intensity': 'light.intensity',
    'wall.color': 'walls.color',
}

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
}


RECORDS['swm/OGBCube-v0'] = _ogb_manipulation('Cube', {})
RECORDS['swm/OGBScene-v0'] = _ogb_manipulation(
    'Scene', {'light.intensity': [0.6]}
)
RECORDS['swm/OGBMaze-v0'] = Record(
    cls='PointMazeLargeNavigate',
    env_name='PointMaze',
    observation_space=_state_space(2),
    observation=('observation',),
    source_info=True,
    source_map=_maze_info,
    gym_step_info=('xy', 'qpos', 'qvel', 'success'),
    step_info=('success',),
    specialize=_maze,
    defaults={'device': 'cpu'},
    leaves=_MAZE_LEAVES,
)


def _info_value(value):
    """An info value as the SWM envs gave it: a Python scalar, a NumPy
    string, or an array."""
    if isinstance(value, np.str_) or not isinstance(
        value, np.ndarray | np.generic
    ):
        return value
    if value.ndim:
        return value.copy()
    return value.item()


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
        self.render_mode = render_mode
        self.action_space = self._pool.single_action_space
        self.observation_space = self._pool.single_observation_space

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
        info = self._info(infos)
        names = self._record.gym_step_info
        if names:
            extra = self._pool.env.source_info(self._pool._state)
            for k in names:
                value = self._pool._last_step.get(k)
                if value is None:
                    value = extra[k].detach().cpu().numpy()
                info[k] = _info_value(value[0])
        return (
            self._observation(infos),
            float(infos['reward'][0, 0]),
            bool(terminated[0]),
            bool(truncated[0]),
            info,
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

    @property
    def _record(self) -> Record:
        return self._pool.record

    def _info(self, infos):
        observation = self._record.observation
        keys = [k for k in self._pool.columns if k not in observation]
        keys += [k for k in infos if k.startswith('variation.')]
        if 'goal' in infos:
            keys.append('goal')
        info = {}
        for k in keys:
            info[k] = _info_value(infos[k][0][0])
        info['env_name'] = self._pool.env_name
        for k, kind in self._record.info_types.items():
            if k in info:
                info[k] = kind(info[k])
        return info


__all__ = ['RECORDS', 'Record', 'SnvEnv']
