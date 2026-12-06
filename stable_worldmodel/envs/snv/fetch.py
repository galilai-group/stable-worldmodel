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
    VariationMap,
    first_column,
    flat_cat,
    per_row,
    swm_box,
)

DEFAULT_VARIATIONS = (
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
_OUTPUTS = ('observation', 'achieved_goal', 'desired_goal')
_GOAL_ENV_IDS = {
    f'Fetch{task}{reward}-v4': (task, bool(reward))
    for task in TASKS
    for reward in ('', 'Dense')
}


def _yaw(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = (quat[..., i] for i in range(4))
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class FetchAdapter(Adapter):
    """SWM Fetch settings on stable-envs.

    ``env_id`` (a Gymnasium-Robotics id) and ``flatten`` choose the task,
    the reward and the observation. ``resolution`` is the size of
    ``gym.make`` frames; stable-envs draws them at 480.

    The variation leaves have the SWM names, bounds and defaults. A reset
    without the ``variation`` option draws :data:`DEFAULT_VARIATIONS`.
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
    ``pool.envs[i].unwrapped`` have it. The step info of a ``gym.make`` env
    has ``is_success``, as Gymnasium-Robotics gives it.

    The step columns come from the stable-envs step outputs; the reset
    columns come from ``env.source_info``.
    """

    exposed = ('compute_reward',)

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
        config = super().configure(kwargs)
        return replace(
            config, cls=record.cls, record=record, frame_size=resolution
        )

    def compute_reward(self, achieved_goal, desired_goal, info=None):
        """The Gymnasium-Robotics reward of ``achieved_goal`` and
        ``desired_goal``, from stable-envs' Fetch ``compute_reward``."""
        return self.pool.env.compute_reward(achieved_goal, desired_goal, info)

    @property
    def has_object(self) -> bool:
        return not self.record.cls.startswith('FetchReach')

    def make_variation(self) -> VariationMap:
        from stable_worldmodel import spaces as swm_spaces

        leaves = {
            'table.color': Leaf(
                space=swm_box(
                    0.0, 1.0, [0.3, 0.3, 0.3], (3,), dtype=np.float64
                ),
                path='table.color',
            ),
            'background.color': Leaf(
                space=swm_box(
                    0.0, 1.0, [0.1, 0.1, 0.1], (3,), dtype=np.float64
                ),
                path='background.color',
                read='variation:sky.color',
            ),
            'light.intensity': Leaf(
                space=swm_box(0.0, 1.0, [0.7], (1,), dtype=np.float64),
                path='light.intensity',
                read=lambda s: s['variation:light.diffuse'].double() * LIGHT0,
            ),
            'camera.angle_delta': Leaf(
                space=swm_box(
                    -10.0, 10.0, [[0.0, 0.0]], (1, 2), dtype=np.float64
                ),
                path='camera.angle_delta',
                read=lambda s: s['task.camera_angle_delta'].reshape(-1, 1, 2),
            ),
            'agent.start_position': Leaf(
                space=swm_box(
                    np.array([1.25, 0.6]),
                    np.array([1.45, 0.9]),
                    [1.3418, 0.7491],
                    dtype=np.float64,
                ),
                path='agent.start_position',
                read=lambda s: s['task.initial_gripper_xpos'][:, :2],
            ),
            'goal.start_position': Leaf(
                space=swm_box(
                    np.array([1.15, 0.6, 0.4247]),
                    np.array([1.45, 0.9, 0.4247]),
                    [1.3, 0.74, 0.4247],
                    dtype=np.float64,
                ),
                path='goal.start_position',
                read='goal',
            ),
            'rendering.transparent_arm': Leaf(
                space=swm_spaces.Discrete(2, init_value=0),
                path='rendering.transparent_arm',
            ),
        }
        object_color = swm_box(
            0.0, 1.0, [0.8, 0.1, 0.1], (3,), dtype=np.float64
        )
        if self.has_object:
            leaves['object.color'] = Leaf(
                space=object_color, path='object.color'
            )
            leaves['block.start_position'] = Leaf(
                space=swm_box(
                    np.array([1.15, 0.6]),
                    np.array([1.45, 0.9]),
                    [1.3, 0.74],
                    dtype=np.float64,
                ),
                path='block.start_position',
                read=lambda s: s['task.initial_object_position'][:, :2],
            )
            leaves['block.angle'] = Leaf(
                space=swm_box(-np.pi, np.pi, [0.0], (1,), dtype=np.float64),
                path='block.angle',
                read='task.initial_object_angle',
            )
            leaves['block.mass'] = Leaf(
                space=swm_box(
                    0.01, 50.0, [OBJECT_MASS], (1,), dtype=np.float64
                ),
                path='block.mass',
            )
        else:
            leaves['object.color'] = Leaf(space=object_color, held=True)
        return VariationMap(leaves, default=DEFAULT_VARIATIONS)

    def reset_options(self, options, rows, state):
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

    def columns(self, state, out, source, rows):
        if out is None:
            info = source()
            pick = torch.as_tensor(rows, device=info['observation'].device)
            parts = {k: info[k][pick] for k in _OUTPUTS}
        else:
            parts = {k: out[k].clone() for k in _OUTPUTS}
        proprio, goal = parts['observation'], parts['desired_goal']
        cols = {
            'proprio': proprio,
            'goal_state': goal,
            'state': flat_cat(proprio, goal).float(),
        }
        if self.record.observation == ('observation',):
            cols['observation'] = cols['state']
        else:
            cols.update(parts)
        return cols

    def gym_info(self, info, phase, source):
        if phase == 'step':
            info['is_success'] = source()['is_success'][0].cpu().numpy()[()]
        return info

    def dataset_options(self, init_row, goal_row, callables=None):
        n = 25 if self.has_object else 10
        start = first_column(
            init_row, 'proprio', 'observation', dtype=np.float64
        )[:n]
        end = first_column(
            goal_row, 'goal_proprio', 'goal_observation', dtype=np.float64
        )[:n]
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
    if flat:
        space = gym.spaces.Box(-np.inf, np.inf, (n + 3,), np.float32)
        observation = ('observation',)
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
        observation = _OUTPUTS
    return Record(
        cls=cls,
        env_name=f'Fetch{task}{reward}-v4',
        observation_space=space,
        observation=observation,
        info=('proprio', 'state', 'goal_state'),
        names={'is_success': 'source_info.is_success'},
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
    'DEFAULT_VARIATIONS',
    'FetchAdapter',
    'RECORDS',
    'fetch_record',
]
