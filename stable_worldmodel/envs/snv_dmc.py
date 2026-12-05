"""Records of the ``swm/*DMControl-v0`` ids, which run on stable-envs.

Importing this module adds them to :data:`stable_worldmodel.envs.snv.RECORDS`.

Each id keeps the SWM variation space of its old wrapper. A leaf that
stable-envs has sets the stable-envs leaf with the same meaning; a leaf that
changed nothing in the old wrapper's model stays in the space and changes
nothing. The observation, ``score``, ``success`` and the task info come from
the stable-envs step output, and after a reset from ``env.source_info``.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.envs.snv import RECORDS, Hooks, Leaf, Record


class DMCHooks(Hooks):
    """Reset options and info names of a DM Control id.

    Args:
        observation: dm_control observation keys, in the order of the flat
            observation.
        info: Task info keys of the old wrapper.
        task_observation: Observation keys of task classes whose observation
            has other keys.
    """

    def __init__(
        self,
        observation: tuple[str, ...],
        info: tuple[str, ...] = (),
        task_observation: dict[str, tuple[str, ...]] | None = None,
    ):
        self.observation = observation
        self.info = info
        self.task_observation = task_observation or {}

    def reset_options(self, pool, swm_options, options, rows):
        out = dict(options)
        out.pop('state', None)
        target = out.pop('target_qpos', None)
        if pool.cls == 'DMCReacherQPosMatch':
            out['target_qpos'] = self._targets(pool, target, rows)
        return out

    @staticmethod
    def _targets(pool, target, rows):
        """``(num_envs, 2)`` target joint angles, NaN where a row has none.

        A row that resets without ``target_qpos`` keeps its target, as the
        old wrapper's task kept it.
        """
        import stable_envs as snv

        b = pool.num_envs
        current = np.full((b, 2), np.nan)
        if pool._state is not None:
            has = snv.get_field(pool._state, 'task/has_target_qpos')
            value = snv.get_field(pool._state, 'task/target_qpos')
            has = has.detach().cpu().numpy().reshape(b).astype(bool)
            current[has] = value.detach().cpu().numpy()[has]
        if target is not None:
            target = np.asarray(target, np.float64)
            if target.shape not in ((2,), (b, 2)):
                raise ValueError(
                    f'target_qpos must have shape (2,) or ({b}, 2), got '
                    f'{target.shape}'
                )
            current[rows] = np.broadcast_to(target, (b, 2))[rows]
        return current

    def after_reset(self, pool, state, swm_options, rows):
        value = swm_options.get('state')
        if value is None:
            return state
        import stable_envs as snv

        qpos = snv.get_field(state, 'qpos').clone()
        qvel = snv.get_field(state, 'qvel').clone()
        nq, nv = qpos.shape[1], qvel.shape[1]
        value = np.asarray(value, np.float64)
        if value.shape != (nq + nv,):
            raise ValueError(
                f'the state option must have shape ({nq + nv},), got '
                f'{value.shape}'
            )
        pick = torch.as_tensor(rows, device=qpos.device)
        qpos[pick] = torch.as_tensor(value[:nq], dtype=qpos.dtype)
        qvel[pick] = torch.as_tensor(value[nq:], dtype=qvel.dtype)
        state = state.clone()
        snv.set_field(state, 'qpos', qpos)
        snv.set_field(state, 'qvel', qvel)
        pool.env.set_state(state)
        return pool.env.get_state()

    def names(self, pool, state, out):
        n = pool.num_envs
        reacher = pool.cls.startswith('DMCReacher')
        source = None
        if out is None or reacher:
            source = pool.env.source_info(state)
        if out is None:
            keys = self.task_observation.get(pool.cls, self.observation)
            observation = torch.cat(
                [source[k].reshape(n, -1) for k in keys], dim=1
            )
            values, info = source, source
        else:
            observation = out['observation']
            values = out
            info = out['info'] if self.info else None
        names = {
            'observation': observation.float(),
            'score': values['score'],
            'success': (
                values['success']
                if 'success' in values.keys()
                else torch.full((n,), float('nan'), dtype=torch.float64)
            ),
        }
        for key in self.info:
            names[key] = info[key]
        if reacher:
            import stable_envs as snv

            target = snv.get_field(state, 'task/target_pos')[:, :2]
            names['target_pos'] = target
            names['finger_pos'] = target - source['to_target']
        return names


def _box(size: int) -> gym.spaces.Box:
    return gym.spaces.Box(
        low=-np.inf, high=np.inf, shape=(size,), dtype=np.float32
    )


def _color(init, target=None) -> Leaf:
    return Leaf(init=init, shape=(3,), dtype=np.float64, target=target)


def _density(target=None) -> Leaf:
    return Leaf(init=1000.0, low=500.0, high=1500.0, target=target)


_GRAVITY = {
    'gravity.x': Leaf(
        init=0.0, low=-5.0, high=5.0, dtype=np.float64, target='gravity.x'
    ),
    'gravity.y': Leaf(
        init=0.0, low=-5.0, high=5.0, dtype=np.float64, target='gravity.y'
    ),
    'gravity.z': Leaf(
        init=-9.81, low=-20.0, high=0.0, dtype=np.float64, target='gravity.z'
    ),
}
_FLOOR_COLOR = Leaf(
    init=[[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]],
    shape=(2, 3),
    dtype=np.float64,
    target='floor.color',
)
_FRICTION = Leaf(init=1.0, target='floor.friction')
_LOCKED = Leaf(init=1, n=2)
_AGENT = _color([0.7, 0.5, 0.3], 'material.self')


def _light(base: float) -> Leaf:
    """``light.intensity``, an absolute diffuse; stable-envs scales the
    model's own diffuse ``base``."""
    return Leaf(
        init=0.7,
        dtype=np.float64,
        target='light.diffuse_scale',
        scale=1.0 / base,
    )


def _target(color=None, shape=None, visibility=None) -> dict[str, Leaf]:
    return {
        'rendering.render_target': Leaf(init=0, n=2, target=visibility),
        'target.color': _color([0.6, 0.3, 0.3], color),
        'target.shape': Leaf(init=1, n=2, target=shape),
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


def _record(cls, env_name, size, observation, leaves, info=(), **kw):
    hooks = DMCHooks(observation, info, kw.pop('task_observation', None))
    names = ('success', 'qpos', 'qvel', 'score', *info)
    if cls == 'DMCReacher':
        names += ('target_pos', 'finger_pos')
    return Record(
        cls=cls,
        env_name=env_name,
        observation_space=_box(size),
        observation=('observation',),
        info=names,
        leaves=leaves,
        action_dtype=np.float64,
        defaults={'device': 'cpu'},
        # The old wrappers dropped it when they recompiled at a reset.
        ignored=('environment_kwargs',),
        hooks=hooks,
        **kw,
    )


def _tasks(prefix: str, *names: str) -> dict[str, str]:
    def title(name):
        return ''.join(
            p.capitalize() for p in name.replace('-', '_').split('_')
        )

    return {name: prefix + title(name) for name in names}


DMC_RECORDS: dict[str, Record] = {
    'swm/AcrobotDMControl-v0': _record(
        'DMCAcrobotBalance',
        'Acrobot',
        6,
        ('orientations', 'velocity'),
        {
            'agent.color': _AGENT,
            'agent.upper_arm_density': _density(),
            'agent.lower_arm_density': _density(),
            'agent.upper_arm_locked': _LOCKED,
            **_GRAVITY,
            'floor.color': _FLOOR_COLOR,
            'target.color': _color([0.6, 0.3, 0.3]),
            'target.shape': Leaf(init=1, n=2),
            'light.intensity': _light(0.7),
        },
    ),
    'swm/PendulumDMControl-v0': _record(
        'DMCPendulumSwingup',
        'Pendulum',
        3,
        ('orientation', 'velocity'),
        {
            'agent.color': _AGENT,
            'agent.pole_density': _density(),
            'agent.mass_density': _density(),
            'agent.mass_shape': Leaf(init=1, n=2),
            **_GRAVITY,
            'floor.color': _FLOOR_COLOR,
            'light.intensity': _light(0.7),
        },
    ),
    'swm/CartpoleDMControl-v0': _record(
        'DMCCartpoleSwingup',
        'Cartpole',
        5,
        ('position', 'velocity'),
        {
            'agent.color': _AGENT,
            'agent.cart_mass': Leaf(
                init=1.0, low=0.5, high=1.5, target='agent.cart_mass'
            ),
            'agent.pole_density': _density(),
            'agent.cart_shape': Leaf(init=1, n=2),
            **_GRAVITY,
            'floor.color': _FLOOR_COLOR,
            'light.intensity': _light(0.7),
        },
    ),
    'swm/ReacherDMControl-v0': _record(
        'DMCReacher',
        'Reacher',
        6,
        ('position', 'to_target', 'velocity'),
        {
            'agent.color': _AGENT,
            'agent.arm_density': _density('agent.arm_density'),
            'agent.finger_density': _density('agent.finger_density'),
            'agent.finger_locked': _LOCKED,
            'floor.color': _FLOOR_COLOR,
            'light.intensity': _light(0.7),
            **_target('material.target', 'target.shape', 'visibility.target'),
        },
        tasks={
            'easy': 'DMCReacherEasy',
            'hard': 'DMCReacher',
            'qpos_match': 'DMCReacherQPosMatch',
        },
    ),
    'swm/CheetahDMControl-v0': _record(
        'DMCCheetahRun',
        'Cheetah',
        17,
        ('position', 'velocity'),
        _locomotion('back_foot_density', 'back_foot_locked'),
        (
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
    'swm/HopperDMControl-v0': _record(
        'DMCHopperHop',
        'Hopper',
        15,
        ('position', 'velocity', 'touch'),
        _locomotion('foot_density', 'foot_locked'),
        ('speed', 'height', 'angmomentum'),
        tasks=_tasks(
            'DMCHopper',
            'stand',
            'hop',
            'hop-backward',
            'flip',
            'flip-backward',
        ),
    ),
    'swm/WalkerDMControl-v0': _record(
        'DMCWalkerWalk',
        'Walker',
        24,
        ('orientations', 'height', 'velocity'),
        _locomotion(
            'left_foot_density',
            'right_knee_locked',
            floor={
                'floor.rotation_y': Leaf(
                    init=0.0,
                    low=-10.0,
                    high=10.0,
                    dtype=np.float64,
                    target='floor.rotation_y',
                )
            },
        ),
        (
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
    'swm/HumanoidDMControl-v0': _record(
        'DMCHumanoidWalk',
        'Humanoid',
        67,
        (
            'joint_angles',
            'head_height',
            'extremities',
            'torso_vertical',
            'com_velocity',
            'velocity',
        ),
        _locomotion('right_lower_arm_density', 'left_knee_locked'),
        ('speed', 'torso_upright', 'head_height'),
        tasks=_tasks('DMCHumanoid', 'stand', 'walk', 'run'),
    ),
    'swm/QuadrupedDMControl-v0': _record(
        'DMCQuadrupedWalk',
        'Quadruped',
        78,
        (
            'egocentric_state',
            'torso_velocity',
            'torso_upright',
            'imu',
            'force_torque',
        ),
        _locomotion(
            'foot_back_left_density',
            'knee_back_left_locked',
            color=_color([0.6, 0.3, 0.3], 'material.self'),
        ),
        ('torso_velocity',),
        tasks=_tasks('DMCQuadruped', 'walk', 'run'),
    ),
    'swm/BallInCupDMControl-v0': _record(
        'DMCBallInCupCatch',
        'BallInCup',
        8,
        ('position', 'velocity'),
        {
            'agent.color': _AGENT,
            'agent.density': _density('agent.density'),
            'ball.color': _color([0.7, 0.5, 0.3]),
            'ball.density': _density('ball.density'),
            'ball.size': Leaf(
                init=0.025, low=0.01, high=0.05, target='ball.size'
            ),
            **_GRAVITY,
            'floor.color': _FLOOR_COLOR,
            'light.intensity': _light(0.6),
            **_target(),
        },
    ),
    'swm/FingerDMControl-v0': _record(
        'DMCFingerTurnHard',
        'Finger',
        12,
        ('position', 'velocity', 'touch', 'target_position', 'dist_to_target'),
        {
            'agent.color': _AGENT,
            'agent.fingertip_density': _density('agent.fingertip_density'),
            'agent.proximal_density': _density('agent.proximal_density'),
            'floor.color': _FLOOR_COLOR,
            'light.intensity': _light(0.6),
            'spinner.color': _color([0.7, 0.5, 0.3], 'spinner.color'),
            'spinner.density': _density('spinner.density'),
            'spinner.friction': Leaf(init=0.1, target='spinner.friction'),
            **_target('material.target', 'target.shape', 'visibility.target'),
        },
        ('hinge_velocity', 'target_position', 'tip_position'),
        tasks={
            'spin': 'DMCFingerSpin',
            'turn_easy': 'DMCFingerTurnEasy',
            'turn_hard': 'DMCFingerTurnHard',
        },
        task_spaces={'DMCFingerSpin': _box(9)},
        # Spin makes the target site transparent at every reset.
        untargeted={
            'DMCFingerSpin': ('rendering.render_target', 'target.color')
        },
        task_observation={
            'DMCFingerSpin': ('position', 'velocity', 'touch'),
        },
    ),
    'swm/ManipulatorDMControl-v0': _record(
        'DMCManipulatorBringBall',
        'Manipulator',
        44,
        (
            'arm_pos',
            'arm_vel',
            'touch',
            'hand_pos',
            'object_pos',
            'object_vel',
            'target_pos',
        ),
        {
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
}
"""``swm/*DMControl-v0`` id -> record."""

RECORDS.update(DMC_RECORDS)

__all__ = ['DMC_RECORDS', 'DMCHooks']
