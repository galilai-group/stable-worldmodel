"""``swm/OGBCube-v0``, ``swm/OGBScene-v0`` and ``swm/OGBMaze-v0`` on
stable-envs' OGBench classes."""

from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.envs.snv.core import (
    Adapter,
    Config,
    Record,
    Renamed,
    per_row,
)

ACTION_HIGH = np.array([0.05, 0.05, 0.05, 0.3, 1.0])
"""OGBench's action range of the Cube and Scene arm."""

ARM_BOUNDS = {
    'Cube': np.array([[0.25, -0.35, 0.20], [0.6, 0.35, 0.35]]),
    'Scene': np.array([[0.25, -0.2, 0.20], [0.6, 0.2, 0.35]]),
}
"""OGBench's arm sampling bounds of Cube and Scene."""

_TARGET_TASKS = np.array(['cube', 'button', 'drawer', 'window'], object)
_STATE_DIM = {'Cube': 28, 'Scene': 40}
_NQ = {'Cube': 21, 'Scene': 25}
_INFO_TYPES = {
    'Cube': {'privileged/target_block': np.int64},
    'Scene': {
        'privileged/button_0_state': np.int64,
        'privileged/button_1_state': np.int64,
        'privileged/target_button_state': np.int64,
    },
}
_LEAVES = (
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
_MAZE_LEAVES = {
    'agent.color': 'agent.color',
    'floor.color': 'floor.color',
    'floor.pixel_encoding': 'floor.pixel_encoding',
    'light.intensity': 'light.intensity',
    'wall.color': 'walls.color',
}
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
_MAZE_STEP_INFO = ('xy', 'prev_qpos', 'prev_qvel', 'qpos', 'qvel')


def normalize_action(action):
    """OGBench's ``normalize_action``: an absolute action to ``[-1, 1]``."""
    low, high = -ACTION_HIGH, ACTION_HIGH
    return np.clip(2 * (action - low) / (high - low) - 1, -1, 1)


def set_new_target(pool, rows, seed=None) -> dict[str, np.ndarray]:
    """Give ``rows`` a new target mid-episode, as SWM's ``set_new_target``.

    The rows then score that target only, until their next reset. The info
    columns of ``rows`` take the new State.

    Args:
        pool: An :class:`SnvPool` of ``swm/OGBCube-v0`` or
            ``swm/OGBScene-v0``.
        rows: A ``(num_envs,)`` bool mask or a sequence of env indices.
        seed: None, or one seed per selected env.

    Returns:
        ``{column: (num_envs, ...) array}`` of the env columns.

    Raises:
        ValueError: If the env was not made with ``mode='data_collection'``.
    """
    if pool.env.source_config.get('mode') != 'data_collection':
        raise ValueError(
            f"{pool.spec.id}: set_new_target needs mode='data_collection'"
        )
    mask = np.zeros(pool.num_envs, bool)
    rows = np.asarray(rows)
    mask[rows if rows.dtype != bool else np.flatnonzero(rows)] = True
    state = pool.env.set_task(mask, seed=seed)
    return pool.update_state(state, mask, snap=True)


def _legacy_set_new_target(pool, index):
    def call(return_info=True, p_stack=0.5):
        # One cube cannot stack, so p_stack has no effect.
        cols = set_new_target(pool, [index])
        if not return_info:
            return None
        info = {k: v[index] for k, v in cols.items()}
        info['env_name'] = pool.env_name
        return info['observation'].copy(), info

    return call


def _square(kwargs: dict, size: int, name: str) -> int:
    height = kwargs.pop('height', size)
    width = kwargs.pop('width', size)
    if height != width:
        raise NotImplementedError(
            f'{name} on stable-envs draws square frames only; got '
            f'height={height}, width={width}'
        )
    return int(height)


def _ob_type(kwargs: dict) -> str:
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


def _host(value) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _frame_column(adapter, rows) -> torch.Tensor:
    """The pixel observation of every env; ``rows`` take this frame."""
    idx = np.flatnonzero(rows)
    frames = adapter.pool.frames(idx)
    if adapter._observation is None:
        shape = (adapter.pool.num_envs, *frames.shape[1:])
        adapter._observation = torch.zeros(
            shape, dtype=frames.dtype, device=frames.device
        )
    adapter._observation[torch.as_tensor(idx, device=frames.device)] = frames
    return adapter._observation


class _Variation(Renamed):
    """``Renamed`` with the float64 Box leaves of the SWM OGBench envs.

    The value of a leaf space follows its ``init_value``, as in the SWM
    envs.
    """

    def expand_spec(self, env):
        from stable_worldmodel import spaces as swm_spaces

        out = {}
        for name, leaf in self._spec.items():
            node = env.variation_space
            for part in leaf.path.split('.'):
                node = node[part]
            if hasattr(node, 'n'):
                space = swm_spaces.Discrete(
                    int(node.n),
                    start=int(getattr(node, 'start', 0)),
                    init_value=int(np.asarray(node.init_value).item()),
                )
            else:
                shape = tuple(node.shape)
                space = swm_spaces.Box(
                    low=np.asarray(node.low, np.float64),
                    high=np.asarray(node.high, np.float64),
                    shape=shape,
                    dtype=np.float64,
                    init_value=np.asarray(node.init_value, np.float64).reshape(
                        shape
                    ),
                )
            out[name] = replace(leaf, space=space)
        return out

    def set_init_value(self, values):
        install = super().set_init_value(values)
        for name in values:
            self.leaf_space(name).reset()
        return install


class ManipulationAdapter(Adapter):
    """SWM OGBench Cube and Scene settings on stable-envs.

    ``ob_type``, ``height`` and ``width`` choose the observation and the
    frame size; frames are square. ``pixel_transparent_arm`` and
    ``visualize_info`` set the arm and target opacity. Only the one-cube
    ``env_type`` and one camera exist. The other arguments, such as
    ``mode`` and ``terminate_at_goal``, pass to stable-envs. The ``state``
    reset option holds ``qpos`` then ``qvel`` (one row or one per env);
    Scene also needs ``button_states``.
    """

    cell = 'Cube'
    defaults: dict = {}

    legacy = {
        '_env_type': lambda pool, i: pool.adapter.env_type,
        '_arm_sampling_bounds': lambda pool, i: (
            ARM_BOUNDS[pool.adapter.cell].copy()
        ),
        '_control_timestep': lambda pool, i: pool.adapter.timestep,
        'normalize_action': lambda pool, i: normalize_action,
        'set_new_target': _legacy_set_new_target,
    }

    def make_variation(self):
        leaves = _LEAVES + (('lock_color',) if self.cell == 'Scene' else ())
        return _Variation(
            dict(zip(leaves, leaves, strict=True)),
            pinned=('agent.ee_start_position',),
        )

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        name = f'swm/OGB{self.cell}-v0'
        single = 'single' if self.cell == 'Cube' else 'scene'
        self.env_type = kwargs.pop('env_type', single)
        if self.env_type != single:
            raise NotImplementedError(
                f'{name} on stable-envs supports one cube only; '
                f'env_type={self.env_type!r} is not supported yet'
            )
        if kwargs.pop('multiview', False):
            raise NotImplementedError(
                f'{name} on stable-envs draws one camera; multiview=True '
                'is not supported yet'
            )
        size = _square(kwargs, self.record.render_size, name)
        self.pixels = _ob_type(kwargs) == 'pixels'
        transparent = kwargs.pop('pixel_transparent_arm', True)
        visualize = kwargs.pop('visualize_info', True)
        self.opacity = {
            'agent.opacity': [0.0 if self.pixels and transparent else 1.0],
            'target.opacity': [1.0 if visualize else 0.0],
        }
        self.timestep = kwargs.get('control_timestep', 0.05)
        kwargs['init_value'] = {
            **self.defaults,
            **dict(kwargs.get('init_value') or {}),
        }
        config = super().configure(kwargs)
        space = (
            _pixel_space(size)
            if self.pixels
            else _state_space(_STATE_DIM[self.cell])
        )
        record = replace(
            config.record, render_size=size, observation_space=space
        )
        return replace(config, record=record, frames=self.pixels)

    def bind(self, pool) -> None:
        super().bind(pool)
        pool.env.set_variation(self.opacity)
        self._observation = None
        self._target = None

    def reset_options(self, options, rows):
        options = dict(options)
        if 'state' in options:
            state = np.asarray(options.pop('state'), np.float64)
            if state.ndim not in (1, 2):
                raise ValueError(
                    'the state reset option must be one row or one row per env'
                )
            if self.cell == 'Scene' and 'button_states' not in options:
                raise ValueError(
                    'swm/OGBScene-v0: the state reset option needs the '
                    "button_states option too, as OGBench's set_state "
                    'takes the button states'
                )
            nq = _NQ[self.cell]
            options['qpos'] = state[..., :nq]
            options['qvel'] = state[..., nq:]
        task = options.get('task_info')
        if isinstance(task, np.ndarray) and task.dtype == object:
            options['task_info'] = list(task)
        return options

    def columns(self, state, out, source, rows):
        info = source()
        cols = {k: info[k] for k in info.keys()}
        goal = cols.pop('goal')
        if self.pixels:
            cols['observation'] = _frame_column(self, rows)
            if out is None:
                self._goal_frames(state, rows)
            cols['target'] = self._target
        else:
            cols['target'] = torch.nan_to_num(goal, nan=0.0)
        if out is not None and 'success' in out.keys():
            success = cols['success']
            cols['success'] = out['success'].to(success).reshape(success.shape)
        if 'privileged/target_task' in cols:
            task = _host(cols['privileged/target_task']).astype(np.int64)
            names = _TARGET_TASKS[task.reshape(-1)]
            if self.cell == 'Scene':
                # SWM's Scene drew the task with NumPy, which gives np.str_.
                names = np.array([np.str_(n) for n in names], object)
            cols['privileged/target_task'] = names
        return cols

    def _goal_frames(self, state, rows):
        """Goal frames of ``rows``; zeros for envs without a goal."""
        size = self.record.render_size
        if self._target is None:
            self._target = np.zeros(
                (self.pool.num_envs, size, size, 3), np.uint8
            )
        mode = _host(state['task.mode']).reshape(-1)
        idx = np.flatnonzero(rows)
        self._target[idx] = 0
        drawn = idx[mode[idx] == 0]
        if len(drawn):
            frames = self.pool._render(drawn, goal=True)
            self._target[drawn] = _host(frames)

    def gym_info(self, info, phase):
        for key, kind in _INFO_TYPES[self.cell].items():
            if key in info:
                info[key] = kind(info[key])
        return info

    def dataset_options(self, init_row, goal_row):
        """A dataset row as the Cube eval callables set it.

        ``qpos`` and ``qvel`` start the env, as ``set_state``. The goal
        row's cube position becomes the task goal, as ``set_target_pos``;
        ``target_quat`` only turned the drawn target marker, so it has no
        stable-envs equivalent.
        """
        if self.cell != 'Cube':
            return super().dataset_options(init_row, goal_row)
        init = _column(init_row, 'privileged/block_0_pos')
        goal = _column(goal_row, 'goal_privileged/block_0_pos')
        return {
            'qpos': np.asarray(init_row['qpos'], np.float64),
            'qvel': np.asarray(init_row['qvel'], np.float64),
            'task_info': {
                'task_name': 'dataset',
                'init_xyzs': np.asarray(init, np.float64).reshape(1, 3),
                'goal_xyzs': np.asarray(goal, np.float64).reshape(1, 3),
            },
        }


def _column(row: dict, name: str):
    """``row[name]``; a dataset that flattened ``/`` to ``_`` also works."""
    for key in (name, name.replace('/', '_')):
        if key in row:
            return row[key]
    raise KeyError(f'the dataset row has no column {name!r}')


class SceneAdapter(ManipulationAdapter):
    cell = 'Scene'
    defaults = {'light.intensity': [0.6]}


class MazeAdapter(Adapter):
    """SWM OGBench maze settings on stable-envs.

    ``loco_env_type`` and ``maze_type`` choose the stable-envs class and
    ``ob_type``, ``height`` and ``width`` the observation; frames are
    square. The ``state`` reset option holds the qpos then the qvel of the
    agent (one row or one per env). The step info of a ``gym.make`` env
    also has ``xy``, ``prev_qpos``, ``prev_qvel``, ``qpos``, ``qvel`` and
    ``success``, as OGBench's step gives them.
    """

    def make_variation(self):
        return _Variation(_MAZE_LEAVES)

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        loco = kwargs.pop('loco_env_type', 'point')
        kind = kwargs.pop('maze_env_type', 'maze')
        maze = kwargs.pop('maze_type', 'large')
        name = 'swm/OGBMaze-v0'
        if kind == 'ball':
            raise NotImplementedError(
                f"{name} on stable-envs does not have OGBench's ball maze "
                "(maze_env_type='ball') yet"
            )
        if kind != 'maze':
            raise ValueError(f"maze_env_type must be 'maze', got {kind!r}")
        if maze == 'arena':
            raise NotImplementedError(
                f"{name} on stable-envs does not have OGBench's arena maze "
                "(maze_type='arena') yet"
            )
        if loco not in _MAZE_QPOS:
            raise ValueError(
                f'loco_env_type must be one of {sorted(_MAZE_QPOS)}, got '
                f'{loco!r}'
            )
        if maze not in _MAZE_SIZES:
            raise ValueError(
                f'maze_type must be one of {_MAZE_SIZES}, got {maze!r}'
            )
        if (loco, maze) == ('humanoid', 'teleport'):
            raise NotImplementedError(
                f'{name} on stable-envs does not have the humanoid teleport '
                'maze yet'
            )
        size = _square(kwargs, self.record.render_size, name)
        ob_type = _ob_type(kwargs)
        kwargs['ob_type'] = ob_type
        self.pixels = ob_type == 'pixels'
        self.qpos, self.qvel = _MAZE_QPOS[loco], _MAZE_QVEL[loco]
        self.fields = self.qpos + self.qvel
        config = super().configure(kwargs)
        space = (
            _pixel_space(size)
            if self.pixels
            else _state_space(_MAZE_STATE_DIM[loco])
        )
        record = replace(
            config.record,
            cls=f'{loco.capitalize()}Maze{maze.capitalize()}Navigate',
            env_name=f'{loco.capitalize()}Maze',
            render_size=size,
            observation_space=space,
        )
        return replace(
            config,
            cls=record.cls,
            record=record,
            frames=self.pixels,
        )

    def bind(self, pool) -> None:
        super().bind(pool)
        self._observation = None
        self._success = None

    def reset_options(self, options, rows):
        options = dict(options)
        if 'state' in options:
            width = sum(n for _, n in self.fields)
            state = np.asarray(options.pop('state'), np.float64)
            if state.shape[-1:] != (width,) or state.ndim not in (1, 2):
                raise ValueError(
                    f'the state reset option must have shape ({width},) '
                    f'or (num_envs, {width})'
                )
        return options

    def after_reset(self, state, options, rows):
        if 'state' not in options:
            return state
        import stable_envs as snv

        width = sum(n for _, n in self.fields)
        values = per_row(options['state'], rows, (width,), np.float64)
        state = state.clone()
        pick = torch.as_tensor(rows, device=state.device)
        start = 0
        parts = {'qpos': [], 'qvel': []}
        for key, fields in (('qpos', self.qpos), ('qvel', self.qvel)):
            for name, n in fields:
                value = snv.get_field(state, name)
                row = torch.as_tensor(values[:, start : start + n]).to(value)
                value[pick] = row[pick]
                snv.set_field(state, name, value)
                parts[key].append(value)
                start += n
        # After a reset, OGBench's previous qpos and qvel are those of the
        # reset.
        for key, part in parts.items():
            name = f'output/prev_{key}'
            prev = snv.get_field(state, name)
            prev[pick] = torch.cat(part, -1)[pick].to(prev)
            snv.set_field(state, name, prev)
        return state

    def columns(self, state, out, source, rows):
        self._success = None
        if out is not None and 'success' in out.keys():
            self._success = out['success']
        if not self.pixels:
            return {'observation': source()['observation']}
        return {'observation': _frame_column(self, rows)}

    def gym_info(self, info, phase):
        if phase != 'step':
            return info
        source = self.pool.source_info()
        for key in _MAZE_STEP_INFO:
            info[key] = _host(source[key])[0].copy()
        success = source['success'] if self._success is None else self._success
        info['success'] = _host(success).reshape(-1)[0].item()
        return info


CUBE = Record(
    cls='OGBCube',
    env_name='Cube',
    observation_space=_state_space(_STATE_DIM['Cube']),
    observation=('observation',),
    adapter=ManipulationAdapter,
)

SCENE = Record(
    cls='OGBScene',
    env_name='Scene',
    observation_space=_state_space(_STATE_DIM['Scene']),
    observation=('observation',),
    render_size=200,
    adapter=SceneAdapter,
)

MAZE = Record(
    cls='PointMazeLargeNavigate',
    env_name='PointMaze',
    observation_space=_state_space(_MAZE_STATE_DIM['point']),
    observation=('observation',),
    adapter=MazeAdapter,
)

RECORDS = {
    'swm/OGBCube-v0': CUBE,
    'swm/OGBScene-v0': SCENE,
    'swm/OGBMaze-v0': MAZE,
}

__all__ = [
    'ACTION_HIGH',
    'ARM_BOUNDS',
    'CUBE',
    'MAZE',
    'ManipulationAdapter',
    'MazeAdapter',
    'RECORDS',
    'SCENE',
    'SceneAdapter',
    'normalize_action',
    'set_new_target',
]
