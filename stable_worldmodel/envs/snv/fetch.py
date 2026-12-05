"""The ``swm/Fetch*`` ids on stable-envs' Fetch classes."""

from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.envs.snv.core import (
    Adapter,
    Config,
    Leaf,
    Record,
    SwmHeld,
    VariationMap,
    per_row,
)

FETCH_DEFAULT_VARIATIONS = (
    'table.color',
    'object.color',
    'light.intensity',
    'background.color',
    'camera.angle_delta',
)
"""SWM leaves that a reset without the ``variation`` option draws."""

TASKS = ('Reach', 'Push', 'Slide', 'PickAndPlace')
# Diffuse light of ``light0`` in the Gymnasium-Robotics Fetch models.
LIGHT0 = 0.8
# Mass of ``object0`` in the Gymnasium-Robotics Fetch models.
OBJECT_MASS = 2.0
_GOAL_ENV_IDS = {
    f'Fetch{task}{reward}-v4': (task, bool(reward))
    for task in TASKS
    for reward in ('', 'Dense')
}


def _box(low, high, init, shape=None):
    from stable_worldmodel import spaces as swm_spaces

    return swm_spaces.Box(
        low=low,
        high=high,
        shape=shape,
        dtype=np.float64,
        init_value=np.array(init, dtype=np.float64),
    )


def _discrete(n, init):
    from stable_worldmodel import spaces as swm_spaces

    return swm_spaces.Discrete(n, init_value=init)


class FetchVariationMap(VariationMap):
    """The SWM Fetch leaves.

    stable-envs takes the SWM names as reset options and draws them as the
    SWM wrapper did. An ``init_value`` leaf passes its value to every reset
    that neither draws nor sets it.
    """

    def set_init_value(self, values):
        for name in values:
            leaf = self.leaves.get(name)
            if leaf is not None and not leaf.held:
                self.leaves[name] = replace(leaf, pinned=True)
        return super().set_init_value(values)


def _cat(*parts):
    return torch.cat([p.reshape(p.shape[0], -1) for p in parts], dim=-1)


def _first(row: dict, *keys) -> np.ndarray:
    for key in keys:
        if key in row:
            return np.asarray(row[key], np.float64)
    raise KeyError(f'the dataset row has none of the columns {list(keys)}')


def _yaw(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = (quat[..., i] for i in range(4))
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class FetchAdapter(Adapter):
    """SWM Fetch settings on stable-envs.

    ``env_id`` and ``flatten`` choose the task, the reward and the
    observation, as the SWM wrapper's arguments did. ``resolution`` is the
    size of ``gym.make`` frames; stable-envs draws them at 480.

    The variation leaves have the SWM names, bounds and defaults. A reset
    without the ``variation`` option draws :data:`FETCH_DEFAULT_VARIATIONS`.
    The start leaves read back the State fields of the reset, the colour
    leaves the stable-envs leaves, ``background.color`` the sky colour and
    ``light.intensity`` the diffuse light. Reach has no object, so SWM draws
    its ``object.color``.

    The ``object_qpos`` reset option, ``(7,)`` or ``(num_envs, 7)``, puts the
    object at a position and quaternion ``(w, x, y, z)``, and ``goal_state``,
    ``(3,)`` or ``(num_envs, 3)``, sets the goal. ``dataset_options`` gives
    both from a dataset row: the object pose of the start row and the
    achieved goal of the goal row. The gripper starts at its reset pose.

    ``compute_reward(achieved_goal, desired_goal, info)`` is stable-envs'
    Fetch ``compute_reward``, which gives the Gymnasium-Robotics reward for
    goal relabelling (HER); ``env.unwrapped`` of a ``gym.make`` env and
    ``policy.state`` have it. The step info of a ``gym.make`` env has
    ``is_success``, as Gymnasium-Robotics gives it.
    """

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        record = self.record
        if 'env_id' in kwargs or 'flatten' in kwargs:
            env_id = kwargs.pop('env_id', record.env_name)
            flat = kwargs.pop(
                'flatten', record.observation == ('observation',)
            )
            if env_id not in _GOAL_ENV_IDS:
                raise ValueError(
                    'Fetch on stable-envs takes env_id FetchReach-v4, '
                    'FetchPush-v4, FetchSlide-v4, FetchPickAndPlace-v4 or '
                    f'their Dense-v4 ids, got {env_id!r}'
                )
            task, dense = _GOAL_ENV_IDS[env_id]
            record = fetch_record(task, dense, bool(flat))
        resolution = int(kwargs.pop('resolution', 224))
        self.record = record
        self.variation = self.make_variation()
        names = {
            **record.names,
            'compute_reward': lambda s: self.pool.env.compute_reward,
        }
        config = super().configure(kwargs)
        return replace(
            config,
            cls=record.cls,
            record=replace(record, names=names),
            frame_size=resolution,
        )

    @property
    def has_object(self) -> bool:
        return not self.record.cls.startswith('FetchReach')

    def _snv_leaf(self, path: str) -> torch.Tensor:
        env = self.pool.env
        for name, offset, width in env.variation_space.flat_layout():
            if name == path:
                return env.get_variation()[:, offset : offset + width]
        raise KeyError(path)

    def make_variation(self) -> VariationMap:
        leaves = {
            'table.color': Leaf(
                space=_box(0.0, 1.0, [0.3, 0.3, 0.3], (3,)), path='table.color'
            ),
            'background.color': Leaf(
                space=_box(0.0, 1.0, [0.1, 0.1, 0.1], (3,)),
                path='background.color',
                read=lambda s: self._snv_leaf('sky.color'),
            ),
            'light.intensity': Leaf(
                space=_box(0.0, 1.0, [0.7], (1,)),
                path='light.intensity',
                read=lambda s: self._snv_leaf('light.diffuse').double()
                * LIGHT0,
            ),
            'camera.angle_delta': Leaf(
                space=_box(-10.0, 10.0, [[0.0, 0.0]], (1, 2)),
                path='camera.angle_delta',
                read=lambda s: s['task.camera_angle_delta'].reshape(-1, 1, 2),
            ),
            'agent.start_position': Leaf(
                space=_box(
                    np.array([1.25, 0.6]),
                    np.array([1.45, 0.9]),
                    [1.3418, 0.7491],
                ),
                path='agent.start_position',
                read=lambda s: s['task.initial_gripper_xpos'][:, :2],
            ),
            'goal.start_position': Leaf(
                space=_box(
                    np.array([1.15, 0.6, 0.4247]),
                    np.array([1.45, 0.9, 0.4247]),
                    [1.3, 0.74, 0.4247],
                ),
                path='goal.start_position',
                read='goal',
            ),
            'rendering.transparent_arm': Leaf(
                space=_discrete(2, 0), path='rendering.transparent_arm'
            ),
        }
        object_color = _box(0.0, 1.0, [0.8, 0.1, 0.1], (3,))
        held = {}
        if self.has_object:
            leaves['object.color'] = Leaf(
                space=object_color, path='object.color'
            )
            leaves['block.start_position'] = Leaf(
                space=_box(
                    np.array([1.15, 0.6]), np.array([1.45, 0.9]), [1.3, 0.74]
                ),
                path='block.start_position',
                read=lambda s: s['task.initial_object_position'][:, :2],
            )
            leaves['block.angle'] = Leaf(
                space=_box(-np.pi, np.pi, [0.0], (1,)),
                path='block.angle',
                read='task.initial_object_angle',
            )
            leaves['block.mass'] = Leaf(
                space=_box(0.01, 50.0, [OBJECT_MASS], (1,)), path='block.mass'
            )
        else:
            held['object.color'] = Leaf(space=object_color)
        if held:
            leaves.update(SwmHeld(held).expand_spec(None))
        return FetchVariationMap(leaves, default=FETCH_DEFAULT_VARIATIONS)

    def reset_options(self, options, rows):
        options = dict(options)
        options.pop('object_qpos', None)
        options.pop('goal_state', None)
        return options

    def after_reset(self, state, options, rows):
        if 'object_qpos' not in options and 'goal_state' not in options:
            return state
        import stable_envs as snv

        if 'object_qpos' in options and not self.has_object:
            raise ValueError('FetchReach has no object for object_qpos')
        state = state.clone()
        pick = torch.as_tensor(np.flatnonzero(rows), device=state.device)
        if 'goal_state' in options:
            goal = per_row(options['goal_state'], rows, (3,), np.float64)
            field = snv.get_field(state, 'goal')
            field[pick] = torch.as_tensor(goal, device=field.device)[pick]
        if 'object_qpos' in options:
            pose = per_row(options['object_qpos'], rows, (7,), np.float64)
            pose[:, 3:] /= np.linalg.norm(pose[:, 3:], axis=-1, keepdims=True)
            values = {
                'qpos': pose,
                'task.initial_object_position': pose[:, :3],
                'task.initial_object_angle': _yaw(pose[:, 3:])[:, None],
            }
            for name, value in values.items():
                field = snv.get_field(state, name)
                value = torch.as_tensor(value, device=field.device)
                if name == 'qpos':
                    field[pick, -7:] = value[pick]
                else:
                    field[pick] = value[pick]
        return state

    def gym_info(self, info, phase):
        if phase == 'step':
            info['is_success'] = (
                self.pool.state['is_success'][0].cpu().numpy()[()]
            )
        return info

    def dataset_options(self, init_row, goal_row):
        n = 25 if self.has_object else 10
        start = _first(init_row, 'proprio', 'observation')[:n]
        end = _first(goal_row, 'goal_proprio', 'goal_observation')[:n]
        if not self.has_object:
            return {'goal_state': end[0:3]}
        from gymnasium_robotics.utils.rotations import euler2quat

        return {
            'object_qpos': np.concatenate(
                [start[3:6], euler2quat(start[11:14])]
            ),
            'goal_state': end[3:6],
        }


def fetch_record(task: str, dense: bool, flat: bool) -> Record:
    """Record of a Fetch task with the dense or sparse reward and the flat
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
        adapter=FetchAdapter,
    )


RECORDS = {
    f'swm/Fetch{task}{kind}-v3': fetch_record(
        task, kind == 'Dense', kind != 'Dict'
    )
    for task in TASKS
    for kind in ('', 'Dense', 'Dict')
}

__all__ = [
    'FETCH_DEFAULT_VARIATIONS',
    'FetchAdapter',
    'FetchVariationMap',
    'RECORDS',
    'fetch_record',
]
