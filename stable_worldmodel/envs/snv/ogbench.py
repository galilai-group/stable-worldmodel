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
    first_column,
    frame_shape,
    per_row,
)

ACTION_HIGH = np.array([0.05, 0.05, 0.05, 0.3, 1.0])
"""OGBench's action range of the Cube and Scene arm."""

ARM_BOUNDS = {
    'Cube': np.array([[0.25, -0.35, 0.20], [0.6, 0.35, 0.35]]),
    'Scene': np.array([[0.25, -0.2, 0.20], [0.6, 0.2, 0.35]]),
}
"""OGBench's arm sampling bounds of Cube and Scene."""

UNMAPPED_LEAVES = (
    'cube.goal_position',
    'cube.goal_yaw',
    'cube.start_position',
    'cube.start_yaw',
)
"""Cube and Scene leaves of the SWM envs that stable-envs does not read
yet: it places the cube and its target as OGBench does. A reset or an
``init_value`` that names them raises ``NotImplementedError``, and
``'all'`` and the ``cube`` group leave them out."""

_TARGET_TASKS = {
    'Cube': np.array(['cube', 'button', 'drawer', 'window'], object),
    # SWM's Scene drew the task with NumPy, which gives np.str_.
    'Scene': np.array(
        [np.str_(n) for n in ('cube', 'button', 'drawer', 'window')], object
    ),
}
_STATE_DIM = {'Cube': 28, 'Scene': 40}
_NQ = {'Cube': 21, 'Scene': 25}
# The position of the cube's free joint in qpos, after the arm and gripper.
_CUBE_XYZ = slice(14, 17)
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
# OGBench maze arguments that stable-envs does not take, with the value
# that changes nothing; None refuses every value.
_MAZE_REFUSED = {
    'maze_unit': 4.0,
    'maze_height': 0.5,
    'physics_timestep': None,
    'control_timestep': None,
    'mode': None,
}


def normalize_action(action):
    """OGBench's ``normalize_action``: an absolute action to ``[-1, 1]``."""
    low, high = -ACTION_HIGH, ACTION_HIGH
    return np.clip(2 * (action - low) / (high - low) - 1, -1, 1)


def set_new_target(pool, rows, seed=None) -> dict[str, np.ndarray]:
    """Give ``rows`` a new target mid-episode, as SWM's ``set_new_target``.

    The rows then score that target only, until their next reset. The info
    columns of ``rows`` take the new State. Each row draws from its own
    generator, so one call for several rows gives the same targets as one
    call per row.

    Args:
        pool: An :class:`SnvPool` of ``swm/OGBCube-v0`` or
            ``swm/OGBScene-v0``.
        rows: A ``(num_envs,)`` bool mask or a sequence of env indices.
        seed: None, or one seed per selected env.

    Returns:
        ``{column: (num_envs, ...) array}`` copies of the env columns.

    Raises:
        ValueError: If the env was not made with ``mode='data_collection'``.
    """
    if pool.adapter.mode != 'data_collection':
        raise ValueError(
            f"{pool.spec.id}: set_new_target needs mode='data_collection'"
        )
    mask = np.zeros(pool.num_envs, bool)
    rows = np.asarray(rows)
    mask[rows if rows.dtype != bool else np.flatnonzero(rows)] = True
    state = pool.env.set_task(mask, seed=seed)
    return pool.update_state(state, mask, snap=True, write=False)


def _legacy_set_new_target(pool, index):
    def call(return_info=True, p_stack=0.5):
        # One cube cannot stack, so p_stack has no effect.
        cols = set_new_target(pool, [index])
        if not return_info:
            return None
        info = {k: v[index] for k, v in cols.items()}
        info['env_name'] = pool.env_name
        return info['observation'], info

    return call


def _refused_call(name: str, use: str):
    def access(pool, index):
        def call(*args, **kwargs):
            raise NotImplementedError(
                f'{name}: envs that run on stable-envs do not support this '
                f'call; {use}'
            )

        return call

    return access


def _refuse_unmapped(names, where: str) -> None:
    named = sorted(set(names) & set(UNMAPPED_LEAVES))
    if named:
        raise NotImplementedError(
            f'{where}: stable-envs places the cube and its target as OGBench '
            f'does and does not read the variation leaves {named} yet, so '
            'they cannot be set or drawn'
        )


class _ManipulationVariation(Renamed):
    """The Cube and Scene leaves; :data:`UNMAPPED_LEAVES` are refused."""

    def expand(self, names) -> list[str]:
        if isinstance(names, list | tuple):
            _refuse_unmapped(names, 'variation')
        return [n for n in super().expand(names) if n not in UNMAPPED_LEAVES]

    def set_init_value(self, values) -> None:
        _refuse_unmapped(values, 'init_value')
        super().set_init_value(values)

    def options(self, options, rows, seeds, given):
        _refuse_unmapped(
            options.get('variation_values') or {}, 'variation_values'
        )
        return super().options(options, rows, seeds, given)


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
    """``'pixels'``, or ``'states'`` for any other value, as in the SWM
    envs."""
    pixels = kwargs.pop('ob_type', 'states') == 'pixels'
    return 'pixels' if pixels else 'states'


def _pixel_space(size):
    return gym.spaces.Box(0, 255, (size, size, 3), np.uint8)


def _state_space(dim):
    return gym.spaces.Box(-np.inf, np.inf, (dim,), np.float64)


def _host(value) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _pixel_observation(pool, state, out, rows) -> torch.Tensor:
    """The frames of ``rows``: of the reset rows after a reset, of every
    env after a step."""
    idx = np.flatnonzero(rows)
    frames = pool.frames(idx)
    if out is None or len(idx) == pool.num_envs:
        return frames
    full = state['observation'].clone()
    full[torch.as_tensor(idx, device=full.device)] = frames.to(full.device)
    return full


class ManipulationAdapter(Adapter):
    """SWM OGBench Cube and Scene settings on stable-envs.

    ``ob_type``, ``height`` and ``width`` choose the observation and the
    frame size; frames are square. An ``ob_type`` other than ``'pixels'``
    gives the state observation, as in the SWM envs.
    ``pixel_transparent_arm`` and ``visualize_info`` set the arm and target
    opacity. Cube has the one-cube ``env_type`` only; Scene accepts and
    ignores ``env_type``, as the SWM Scene did. There is one camera. The
    other arguments (``mode``, ``terminate_at_goal``, ``success_timing``,
    ``permute_blocks``, ``use_oracle_rep``, ``physics_timestep``,
    ``control_timestep`` and ``reward_task_id``) go to stable-envs. The
    ``state`` reset option holds ``qpos`` then ``qvel`` (one row or one per
    env); Scene also needs ``button_states``.
    """

    cell = 'Cube'
    defaults: dict = {}
    dataset_callables = frozenset({'set_state', 'set_target_pos'})

    legacy = {
        '_env_type': lambda pool, i: pool.adapter.env_type,
        '_arm_sampling_bounds': lambda pool, i: (
            ARM_BOUNDS[pool.adapter.cell].copy()
        ),
        '_control_timestep': lambda pool, i: pool.adapter.timestep,
        'normalize_action': lambda pool, i: normalize_action,
        'set_new_target': _legacy_set_new_target,
        'set_state': _refused_call(
            'set_state', 'reset with the state option instead'
        ),
        'set_target_pos': _refused_call(
            'set_target_pos',
            'reset with the task_info option, or use evaluate(dataset=...), '
            'whose dataset mapping sets the goal',
        ),
    }

    def make_variation(self):
        leaves = _LEAVES + (('lock_color',) if self.cell == 'Scene' else ())
        return _ManipulationVariation(
            dict(zip(leaves, leaves, strict=True)),
            pinned=('agent.ee_start_position',),
            default=(),
            dtype=np.float64,
        )

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        name = f'swm/OGB{self.cell}-v0'
        if self.cell == 'Cube':
            self.env_type = kwargs.pop('env_type', 'single')
            if self.env_type != 'single':
                raise NotImplementedError(
                    f'{name} on stable-envs supports one cube only; '
                    f'env_type={self.env_type!r} is not supported yet'
                )
        else:
            self.env_type = kwargs.pop('env_type', 'scene')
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
        self.mode = kwargs.get('mode', 'task')
        self.reward_task_id = kwargs.get('reward_task_id')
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

    def reset_options(self, options, rows, state):
        options = dict(options)
        if 'state' in options:
            value = np.asarray(options.pop('state'), np.float64)
            if value.ndim not in (1, 2):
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
            options['qpos'] = value[..., :nq]
            options['qvel'] = value[..., nq:]
        return options

    def columns(self, state, out, source, rows):
        info = source()
        cols = {k: info[k] for k in info.keys()}
        goal = cols.pop('goal')
        if self.pixels:
            cols['observation'] = _pixel_observation(
                self.pool, state, out, rows
            )
            cols['target'] = (
                self._goal_frames(state, rows)
                if out is None
                else state['target']
            )
        else:
            cols['target'] = torch.nan_to_num(goal, nan=0.0)
        if out is not None and 'success' in out.keys():
            success = cols['success']
            cols['success'] = out['success'].to(success).reshape(success.shape)
        if 'privileged/target_task' in cols:
            task = _host(cols['privileged/target_task']).astype(np.int64)
            cols['privileged/target_task'] = _TARGET_TASKS[self.cell][
                task.reshape(-1)
            ]
        return cols

    def _goal_frames(self, state, rows) -> torch.Tensor:
        """Goal frames of the reset rows; zeros for envs without a goal
        (data-collection mode)."""
        idx = np.flatnonzero(rows)
        height, width = frame_shape(self.record.render_size)
        out = torch.zeros(
            (len(idx), height, width, 3),
            dtype=torch.uint8,
            device=self.pool.device,
        )
        mode = _host(state['task.mode']).reshape(-1)[idx]
        drawn = np.flatnonzero(mode == 0)
        if len(drawn):
            frames = self.pool.frames(idx[drawn], goal=True)
            out[torch.as_tensor(drawn, device=out.device)] = frames.to(
                out.device
            )
        return out

    def gym_info(self, info, phase, source):
        for key, kind in _INFO_TYPES[self.cell].items():
            if key in info:
                info[key] = kind(info[key])
        return info

    def dataset_options(self, init_row, goal_row, callables=None):
        """A dataset row as the Cube eval callables set it.

        ``qpos`` and ``qvel`` start the env, as ``set_state``. The goal
        row's cube position becomes the task goal, as ``set_target_pos``;
        ``target_quat`` only turned the drawn target marker, so it has no
        stable-envs equivalent. The task start (``init_xyzs``) is the cube
        position in ``qpos``; it has no effect, because ``qpos`` sets the
        start.

        Raises:
            ValueError: If the env has a ``reward_task_id``: the goal of
                that task would replace the dataset goal.
        """
        if self.cell != 'Cube':
            return super().dataset_options(init_row, goal_row, callables)
        if self.reward_task_id is not None:
            raise ValueError(
                f'{self.record_id()}: evaluate(dataset=...) scores each env '
                'against its dataset goal, but '
                f'reward_task_id={self.reward_task_id} replaces that goal '
                'with the goal of a task; make the env without '
                'reward_task_id'
            )
        qpos = np.asarray(init_row['qpos'], np.float64)
        goal = first_column(
            goal_row,
            'goal_privileged/block_0_pos',
            'goal_privileged_block_0_pos',
            dtype=np.float64,
        )
        return {
            'qpos': qpos,
            'qvel': np.asarray(init_row['qvel'], np.float64),
            'task_info': {
                'task_name': 'dataset',
                'init_xyzs': qpos[_CUBE_XYZ].reshape(1, 3),
                'goal_xyzs': goal.reshape(1, 3),
            },
        }


class SceneAdapter(ManipulationAdapter):
    cell = 'Scene'
    defaults = {'light.intensity': [0.6]}


class MazeAdapter(Adapter):
    """SWM OGBench maze settings on stable-envs.

    ``loco_env_type`` and ``maze_type`` choose the stable-envs class, and
    ``ob_type``, ``height`` and ``width`` the observation; frames are
    square. An ``ob_type`` other than ``'pixels'`` gives the state
    observation. ``use_oracle_rep`` has no effect, as in the SWM env (it
    changed only the ``goal`` of OGBench's info, which the SWM env
    removed). ``terminate_at_goal``, ``success_timing``,
    ``add_noise_to_goal`` and ``reward_task_id`` go to stable-envs. The
    ``state`` reset option holds the qpos then the qvel of the agent (one
    row or one per env). The step info of a ``gym.make`` env also has
    ``xy``, ``prev_qpos``, ``prev_qvel``, ``qpos``, ``qvel`` and
    ``success``, as OGBench's step gives them.
    """

    def make_variation(self):
        return Renamed(_MAZE_LEAVES, dtype=np.float64)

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
        for key, neutral in _MAZE_REFUSED.items():
            if key not in kwargs:
                continue
            value = kwargs.pop(key)
            if neutral is None or value != neutral:
                raise NotImplementedError(
                    f'{name} on stable-envs does not take {key} yet; got '
                    f'{key}={value!r}'
                )
        kwargs.pop('use_oracle_rep', None)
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
        self._success = None

    def reset_options(self, options, rows, state):
        options = dict(options)
        if 'state' in options:
            width = sum(n for _, n in self.fields)
            value = np.asarray(options.pop('state'), np.float64)
            if value.shape[-1:] != (width,) or value.ndim not in (1, 2):
                raise ValueError(
                    f'the state reset option must have shape ({width},) '
                    f'or (num_envs, {width})'
                )
        return options

    def after_reset(self, state, options, rows):
        # The stable-envs mazes have no qpos and qvel reset options yet, so
        # the state option goes into the State fields.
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
        if self.pixels:
            return {
                'observation': _pixel_observation(self.pool, state, out, rows)
            }
        return {'observation': source()['observation']}

    def gym_info(self, info, phase, source):
        if phase != 'step':
            return info
        values = source()
        for key in _MAZE_STEP_INFO:
            info[key] = _host(values[key])[0].copy()
        success = values['success'] if self._success is None else self._success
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
    'UNMAPPED_LEAVES',
    'normalize_action',
    'set_new_target',
]
