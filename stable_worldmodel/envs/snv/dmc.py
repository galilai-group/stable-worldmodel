"""The ``swm/*DMControl-v0`` ids on stable-envs' DM Control classes.

Each id keeps the SWM variation space of its old wrapper. SWM draws every
leaf (:class:`SwmHeld`); a leaf that stable-envs has passes its value to the
stable-envs leaf with the same meaning at each reset, and a leaf that
changed nothing in the old wrapper's model changes nothing. The
observation, ``score``, ``success`` and the task info come from the
stable-envs step output, and after a reset from ``source_info``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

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


@dataclass(frozen=True)
class Held:
    """One SWM leaf of a DM Control id; it builds a fresh space per pool.

    Attributes:
        init: Default value.
        low: Lower bound of a Box leaf.
        high: Upper bound of a Box leaf.
        shape: Shape of a Box leaf.
        dtype: dtype of a Box leaf.
        n: Number of values of a Discrete leaf, or None for a Box leaf.
        path: stable-envs leaf that takes the value, or None if the leaf
            changes nothing.
        to_snv: Map from SWM values to the values of ``path``.
    """

    init: Any
    low: Any = 0.0
    high: Any = 1.0
    shape: tuple[int, ...] = (1,)
    dtype: Any = np.float32
    n: int | None = None
    path: str | None = None
    to_snv: Callable | None = None

    def leaf(self, dead: bool = False) -> Leaf:
        from stable_worldmodel import spaces as swm_spaces

        if self.n is not None:
            space = swm_spaces.Discrete(self.n, init_value=int(self.init))
        else:
            init = np.asarray(self.init, self.dtype).reshape(self.shape)
            space = swm_spaces.Box(
                low=self.low,
                high=self.high,
                shape=self.shape,
                dtype=self.dtype,
                init_value=init,
            )
        if dead or self.path is None:
            return Leaf(space=space)
        return Leaf(space=space, path=self.path, to_snv=self.to_snv)


@dataclass(frozen=True)
class DMCSpec:
    """What a DM Control id maps, apart from its record.

    Attributes:
        keys: dm_control observation keys, in the order of the flat
            observation.
        leaves: ``{SWM leaf: Held}``, the variation space of the old wrapper.
        info: Task info keys of the old wrapper.
        tasks: ``{task: stable-envs class}``; empty for an id without the
            ``task`` argument.
        task_keys: Observation keys of task classes with other keys.
        dead: ``{stable-envs class: SWM leaves}`` that change nothing in
            that class.
    """

    keys: tuple[str, ...]
    leaves: Mapping[str, Held]
    info: tuple[str, ...] = ()
    tasks: Mapping[str, str] = field(default_factory=dict)
    task_keys: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    dead: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


class DMCAdapter(Adapter):
    """SWM DM Control settings on stable-envs.

    ``task`` selects the stable-envs class. ``seed`` and
    ``environment_kwargs`` are accepted and have no effect: the old
    wrappers seeded at reset and dropped ``environment_kwargs`` when they
    recompiled the model. The ``state`` reset option (``qpos`` and ``qvel``,
    concatenated; one row or one row per env) becomes the stable-envs
    ``qpos`` and ``qvel`` options. ``target_qpos`` sets the target of the
    Reacher ``qpos_match`` task; an env that resets without it keeps its
    target, as the old task did. ``state.observation`` is the
    ``observation`` column of every env.
    """

    spec: DMCSpec

    def __init__(self, record: Record):
        self.cls = record.cls
        self._observation = None
        super().__init__(record)

    def make_variation(self) -> VariationMap:
        dead = set(self.spec.dead.get(self.cls, ()))
        return SwmHeld(
            {
                name: held.leaf(dead=name in dead)
                for name, held in self.spec.leaves.items()
            }
        )

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        task = kwargs.pop('task', None)
        kwargs.pop('seed', None)
        kwargs.pop('environment_kwargs', None)
        config = super().configure(kwargs)
        cls = self.record.cls
        if task is not None:
            if not self.spec.tasks:
                raise TypeError(
                    f'{self.record.env_name} takes no task argument'
                )
            if task not in self.spec.tasks:
                raise ValueError(
                    f"Unknown task '{task}'. Must be one of "
                    f'{list(self.spec.tasks)}'
                )
            cls = self.spec.tasks[task]
        self.cls = cls
        self.variation = self.make_variation()
        size = _SIZES.get(cls)
        record = replace(
            self.record,
            names={
                **self.record.names,
                'observation': lambda s: self._observation,
            },
        )
        if size is not None:
            record = replace(record, observation_space=_box(size))
        return replace(config, cls=cls, record=record)

    def reset_options(self, options, rows):
        out = dict(options)
        state = out.pop('state', None)
        target = out.pop('target_qpos', None)
        if state is not None:
            out['qpos'], out['qvel'] = self._split(state, rows)
        if self.cls == 'DMCReacherQPosMatch':
            out['target_qpos'] = self._targets(target, rows)
        return out

    def _split(self, state, rows):
        """``(qpos, qvel)`` of the ``state`` option."""
        import stable_envs as snv

        current = self.pool._state
        if current is None:
            current = self.pool.env.get_state()
        nq = snv.get_field(current, 'qpos').shape[-1]
        nv = snv.get_field(current, 'qvel').shape[-1]
        value = np.asarray(state, np.float64)
        if value.shape[-1:] != (nq + nv,):
            raise ValueError(
                f'the state option must have shape ({nq + nv},) or '
                f'({len(rows)}, {nq + nv}), got {value.shape}'
            )
        value = per_row(value, rows, (nq + nv,), np.float64)
        return value[:, :nq], value[:, nq:]

    def _targets(self, target, rows):
        """``(num_envs, 2)`` target joint angles, NaN where a row has none.

        A row that resets without ``target_qpos`` keeps its target.
        """
        b = len(rows)
        current = np.full((b, 2), np.nan)
        pool = self.pool
        if pool._state is not None:
            has = pool.state['task.has_target_qpos']
            value = pool.state['task.target_qpos']
            has = has.detach().cpu().numpy().reshape(b).astype(bool)
            current[has] = value.detach().cpu().numpy()[has]
        if target is not None:
            current[rows] = per_row(target, rows, (2,), np.float64)[rows]
        return current

    def columns(self, state, out, source, rows):
        n = len(rows)
        if out is None:
            info = source()
            keys = self.spec.task_keys.get(self.cls, self.spec.keys)
            observation = torch.cat(
                [info[k].reshape(n, -1) for k in keys], dim=1
            )
            values = task = info
        else:
            observation = out['observation']
            values = out
            task = out['info'] if self.spec.info else None
        observation = observation.float()
        if out is None and self._observation is not None:
            # A partial reset keeps the step observation of the other envs.
            keep = torch.as_tensor(~rows, device=observation.device)
            observation = torch.where(
                keep[:, None], self._observation, observation
            )
        self._observation = observation
        if 'success' in values.keys():
            success = values['success']
        else:
            success = torch.full(
                (n,),
                float('nan'),
                dtype=torch.float64,
                device=observation.device,
            )
        cols = {
            'observation': observation,
            'success': success,
            'qpos': state['qpos'],
            'qvel': state['qvel'],
            'score': values['score'],
        }
        for key in self.spec.info:
            cols[key] = task[key]
        if self.cls.startswith('DMCReacher'):
            cols['target_pos'] = state['task.target_pos'][:, :2]
            cols['finger_pos'] = source()['finger_position']
        return cols

    def dataset_options(self, init_row, goal_row):
        """Start at the dataset's ``qpos`` and ``qvel``; the Reacher
        ``qpos_match`` task also takes ``goal_qpos`` as its target, as the
        ``set_state`` and ``set_target_qpos`` calls of
        ``scripts/plan/config/reacher.yaml`` did."""
        qpos = np.asarray(init_row['qpos'], np.float64).reshape(-1)
        qvel = np.asarray(init_row['qvel'], np.float64).reshape(-1)
        options = {'state': np.concatenate([qpos, qvel])}
        if self.cls == 'DMCReacherQPosMatch':
            target = np.asarray(goal_row['goal_qpos'], np.float64)
            options['target_qpos'] = target.reshape(-1)[:2]
        return options


def _box(size: int) -> gym.spaces.Box:
    return gym.spaces.Box(
        low=-np.inf, high=np.inf, shape=(size,), dtype=np.float32
    )


def _color(init, path=None) -> Held:
    return Held(init=init, shape=(3,), dtype=np.float64, path=path)


def _density(path=None) -> Held:
    return Held(init=1000.0, low=500.0, high=1500.0, path=path)


def _flat(value):
    """``(..., 2, 3)`` floor colours as the 6 values of the stable-envs
    leaf."""
    value = np.asarray(value)
    return value.reshape(*value.shape[:-2], -1)


_GRAVITY = {
    'gravity.x': Held(
        init=0.0, low=-5.0, high=5.0, dtype=np.float64, path='gravity.x'
    ),
    'gravity.y': Held(
        init=0.0, low=-5.0, high=5.0, dtype=np.float64, path='gravity.y'
    ),
    'gravity.z': Held(
        init=-9.81, low=-20.0, high=0.0, dtype=np.float64, path='gravity.z'
    ),
}
_FLOOR_COLOR = Held(
    init=[[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]],
    shape=(2, 3),
    dtype=np.float64,
    path='floor.color',
    to_snv=_flat,
)
_FRICTION = Held(init=1.0, path='floor.friction')
_LOCKED = Held(init=1, n=2)
_AGENT = _color([0.7, 0.5, 0.3], 'material.self')


def _light(base: float) -> Held:
    """``light.intensity``, an absolute diffuse; stable-envs scales the
    model's own diffuse ``base``."""
    return Held(
        init=0.7,
        dtype=np.float64,
        path='light.diffuse_scale',
        to_snv=lambda value: np.asarray(value) / base,
    )


def _target(color=None, shape=None, visibility=None) -> dict[str, Held]:
    return {
        'rendering.render_target': Held(init=0, n=2, path=visibility),
        'target.color': _color([0.6, 0.3, 0.3], color),
        'target.shape': Held(init=1, n=2, path=shape),
    }


def _locomotion(other, locked, *, color=_AGENT, floor=None):
    return {
        'agent.color': color,
        'agent.torso_density': _density('agent.torso_density'),
        f'agent.{other}': _density(f'agent.{other}'),
        f'agent.{locked}': _LOCKED,
        'floor.color': _FLOOR_COLOR,
        'floor.friction': _FRICTION,
        **(floor or {}),
        **_GRAVITY,
        'light.intensity': _light(0.7),
    }


def _tasks(prefix: str, *names: str) -> dict[str, str]:
    def title(name):
        return ''.join(
            p.capitalize() for p in name.replace('-', '_').split('_')
        )

    return {name: prefix + title(name) for name in names}


# Observation sizes of task classes whose observation differs from the
# record's.
_SIZES = {'DMCFingerSpin': 9}


def _record(cls, env_name, size, spec: DMCSpec) -> Record:
    info = ('success', 'qpos', 'qvel', 'score', *spec.info)
    if cls == 'DMCReacher':
        info += ('target_pos', 'finger_pos')
    adapter = type(f'{env_name}Adapter', (DMCAdapter,), {'spec': spec})
    return Record(
        cls=cls,
        env_name=env_name,
        observation_space=_box(size),
        observation=('observation',),
        info=info,
        action_dtype=np.float64,
        adapter=adapter,
    )


RECORDS: dict[str, Record] = {
    'swm/AcrobotDMControl-v0': _record(
        'DMCAcrobotBalance',
        'Acrobot',
        6,
        DMCSpec(
            keys=('orientations', 'velocity'),
            leaves={
                'agent.color': _AGENT,
                'agent.upper_arm_density': _density(),
                'agent.lower_arm_density': _density(),
                'agent.upper_arm_locked': _LOCKED,
                **_GRAVITY,
                'floor.color': _FLOOR_COLOR,
                'target.color': _color([0.6, 0.3, 0.3]),
                'target.shape': Held(init=1, n=2),
                'light.intensity': _light(0.7),
            },
        ),
    ),
    'swm/PendulumDMControl-v0': _record(
        'DMCPendulumSwingup',
        'Pendulum',
        3,
        DMCSpec(
            keys=('orientation', 'velocity'),
            leaves={
                'agent.color': _AGENT,
                'agent.pole_density': _density(),
                'agent.mass_density': _density(),
                'agent.mass_shape': Held(init=1, n=2),
                **_GRAVITY,
                'floor.color': _FLOOR_COLOR,
                'light.intensity': _light(0.7),
            },
        ),
    ),
    'swm/CartpoleDMControl-v0': _record(
        'DMCCartpoleSwingup',
        'Cartpole',
        5,
        DMCSpec(
            keys=('position', 'velocity'),
            leaves={
                'agent.color': _AGENT,
                'agent.cart_mass': Held(
                    init=1.0, low=0.5, high=1.5, path='agent.cart_mass'
                ),
                'agent.pole_density': _density(),
                'agent.cart_shape': Held(init=1, n=2),
                **_GRAVITY,
                'floor.color': _FLOOR_COLOR,
                'light.intensity': _light(0.7),
            },
        ),
    ),
    'swm/ReacherDMControl-v0': _record(
        'DMCReacher',
        'Reacher',
        6,
        DMCSpec(
            keys=('position', 'to_target', 'velocity'),
            leaves={
                'agent.color': _AGENT,
                'agent.arm_density': _density('agent.arm_density'),
                'agent.finger_density': _density('agent.finger_density'),
                'agent.finger_locked': _LOCKED,
                'floor.color': _FLOOR_COLOR,
                'light.intensity': _light(0.7),
                **_target(
                    'material.target', 'target.shape', 'visibility.target'
                ),
            },
            tasks={
                'easy': 'DMCReacherEasy',
                'hard': 'DMCReacher',
                'qpos_match': 'DMCReacherQPosMatch',
            },
        ),
    ),
    'swm/CheetahDMControl-v0': _record(
        'DMCCheetahRun',
        'Cheetah',
        17,
        DMCSpec(
            keys=('position', 'velocity'),
            leaves=_locomotion('back_foot_density', 'back_foot_locked'),
            info=(
                'speed',
                'torso_height',
                'bfoot_height',
                'ffoot_height',
                'angmomentum',
            ),
            tasks=_tasks(
                'DMCCheetah',
                'run',
                'run-backward',
                'stand-front',
                'stand-back',
                'jump',
                'run-front',
                'run-back',
                'lie-down',
                'legs-up',
                'flip',
                'flip-backward',
            ),
        ),
    ),
    'swm/HopperDMControl-v0': _record(
        'DMCHopperHop',
        'Hopper',
        15,
        DMCSpec(
            keys=('position', 'velocity', 'touch'),
            leaves=_locomotion('foot_density', 'foot_locked'),
            info=('speed', 'height', 'angmomentum'),
            tasks=_tasks(
                'DMCHopper',
                'stand',
                'hop',
                'hop-backward',
                'flip',
                'flip-backward',
            ),
        ),
    ),
    'swm/WalkerDMControl-v0': _record(
        'DMCWalkerWalk',
        'Walker',
        24,
        DMCSpec(
            keys=('orientations', 'height', 'velocity'),
            leaves=_locomotion(
                'left_foot_density',
                'right_knee_locked',
                floor={
                    'floor.rotation_y': Held(
                        init=0.0,
                        low=-10.0,
                        high=10.0,
                        dtype=np.float64,
                        path='floor.rotation_y',
                    )
                },
            ),
            info=(
                'speed',
                'torso_height',
                'torso_upright',
                'left_foot_height',
                'right_foot_height',
                'left_thigh_height',
                'right_thigh_height',
            ),
            tasks=_tasks(
                'DMCWalker',
                'stand',
                'walk',
                'run',
                'walk-backward',
                'arabesque',
                'lie_down',
                'legs_up',
                'flip',
            ),
        ),
    ),
    'swm/HumanoidDMControl-v0': _record(
        'DMCHumanoidWalk',
        'Humanoid',
        67,
        DMCSpec(
            keys=(
                'joint_angles',
                'head_height',
                'extremities',
                'torso_vertical',
                'com_velocity',
                'velocity',
            ),
            leaves=_locomotion('right_lower_arm_density', 'left_knee_locked'),
            info=('speed', 'torso_upright', 'head_height'),
            tasks=_tasks('DMCHumanoid', 'stand', 'walk', 'run'),
        ),
    ),
    'swm/QuadrupedDMControl-v0': _record(
        'DMCQuadrupedWalk',
        'Quadruped',
        78,
        DMCSpec(
            keys=(
                'egocentric_state',
                'torso_velocity',
                'torso_upright',
                'imu',
                'force_torque',
            ),
            leaves=_locomotion(
                'foot_back_left_density',
                'knee_back_left_locked',
                color=_color([0.6, 0.3, 0.3], 'material.self'),
            ),
            info=('torso_velocity',),
            tasks=_tasks('DMCQuadruped', 'walk', 'run'),
        ),
    ),
    'swm/BallInCupDMControl-v0': _record(
        'DMCBallInCupCatch',
        'BallInCup',
        8,
        DMCSpec(
            keys=('position', 'velocity'),
            leaves={
                'agent.color': _AGENT,
                'agent.density': _density('agent.density'),
                'ball.color': _color([0.7, 0.5, 0.3]),
                'ball.density': _density('ball.density'),
                'ball.size': Held(
                    init=0.025, low=0.01, high=0.05, path='ball.size'
                ),
                **_GRAVITY,
                'floor.color': _FLOOR_COLOR,
                'light.intensity': _light(0.6),
                **_target(),
            },
        ),
    ),
    'swm/FingerDMControl-v0': _record(
        'DMCFingerTurnHard',
        'Finger',
        12,
        DMCSpec(
            keys=(
                'position',
                'velocity',
                'touch',
                'target_position',
                'dist_to_target',
            ),
            leaves={
                'agent.color': _AGENT,
                'agent.fingertip_density': _density('agent.fingertip_density'),
                'agent.proximal_density': _density('agent.proximal_density'),
                'floor.color': _FLOOR_COLOR,
                'light.intensity': _light(0.6),
                'spinner.color': _color([0.7, 0.5, 0.3], 'spinner.color'),
                'spinner.density': _density('spinner.density'),
                'spinner.friction': Held(init=0.1, path='spinner.friction'),
                **_target(
                    'material.target', 'target.shape', 'visibility.target'
                ),
            },
            info=('hinge_velocity', 'target_position', 'tip_position'),
            tasks={
                'spin': 'DMCFingerSpin',
                'turn_easy': 'DMCFingerTurnEasy',
                'turn_hard': 'DMCFingerTurnHard',
            },
            task_keys={'DMCFingerSpin': ('position', 'velocity', 'touch')},
            # Spin makes the target site transparent at every reset.
            dead={
                'DMCFingerSpin': ('rendering.render_target', 'target.color')
            },
        ),
    ),
    'swm/ManipulatorDMControl-v0': _record(
        'DMCManipulatorBringBall',
        'Manipulator',
        44,
        DMCSpec(
            keys=(
                'arm_pos',
                'arm_vel',
                'touch',
                'hand_pos',
                'object_pos',
                'object_vel',
                'target_pos',
            ),
            leaves={
                'agent.color': _AGENT,
                'agent.hand_density': _density('agent.hand_density'),
                'agent.upper_arm_density': _density('agent.upper_arm_density'),
                'agent.upper_arm_length': _density(),
                'floor.color': _FLOOR_COLOR,
                'light.intensity': _light(0.6),
                **_target(
                    'material.target',
                    'target_ball.shape',
                    'visibility.target_ball',
                ),
            },
        ),
    ),
}
"""``swm/*DMControl-v0`` id -> record."""

__all__ = ['RECORDS', 'DMCAdapter', 'DMCSpec', 'Held']
