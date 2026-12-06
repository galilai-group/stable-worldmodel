"""DM Control ids on stable-envs against the SWM wrappers they replace.

The old wrappers (``legacy/dmcontrol``) step dm_control, so they are the
reference for observations, rewards, flags, info columns, variation spaces
and frames.
"""

import functools
import pickle
import types
import warnings
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

import stable_worldmodel as swm
from stable_worldmodel.envs.snv import RECORDS
from stable_worldmodel.world import SnvPool

from ._snv import FakeDataset, actions, mse
from .legacy import dmcontrol as legacy

pytest.importorskip('dm_control')
# stable-envs runs DM Control on MuJoCo 3.17 (the dmc extra).
pytest.importorskip('mujoco', minversion='3.17')

WRAPPERS = {
    'swm/AcrobotDMControl-v0': 'acrobot.AcrobotDMControlWrapper',
    'swm/PendulumDMControl-v0': 'pendulum.PendulumDMControlWrapper',
    'swm/CartpoleDMControl-v0': 'cartpole.CartpoleDMControlWrapper',
    'swm/ReacherDMControl-v0': 'reacher.ReacherDMControlWrapper',
    'swm/CheetahDMControl-v0': 'cheetah.CheetahDMControlWrapper',
    'swm/HopperDMControl-v0': 'hopper.HopperDMControlWrapper',
    'swm/WalkerDMControl-v0': 'walker.WalkerDMControlWrapper',
    'swm/HumanoidDMControl-v0': 'humanoid.HumanoidDMControlWrapper',
    'swm/QuadrupedDMControl-v0': 'quadruped.QuadrupedDMControlWrapper',
    'swm/BallInCupDMControl-v0': 'ball_in_cup.BallInCupDMControlWrapper',
    'swm/FingerDMControl-v0': 'finger.FingerDMControlWrapper',
    'swm/ManipulatorDMControl-v0': 'manipulator.ManipulatorDMControlWrapper',
}
IDS = list(WRAPPERS)
# One id of each stable-envs renderer.
SHORT = ['swm/CartpoleDMControl-v0', 'swm/CheetahDMControl-v0']
STEPS = 200
# Ids whose bodies touch the floor in a random rollout.
CONTACT = {
    'swm/CheetahDMControl-v0',
    'swm/HopperDMControl-v0',
    'swm/WalkerDMControl-v0',
    'swm/HumanoidDMControl-v0',
    'swm/QuadrupedDMControl-v0',
}
# Physics values that float32 holds exactly, for every id with physics.
PHYSICS = {
    'swm/AcrobotDMControl-v0': {'gravity.z': [-12.5]},
    'swm/PendulumDMControl-v0': {'gravity.z': [-7.5], 'gravity.x': [1.25]},
    'swm/CartpoleDMControl-v0': {
        'agent.cart_mass': [1.25],
        'gravity.z': [-12.5],
    },
    'swm/ReacherDMControl-v0': {'agent.arm_density': [750.0]},
    'swm/CheetahDMControl-v0': {
        'agent.torso_density': [1250.0],
        'floor.friction': [0.5],
        'gravity.z': [-12.5],
    },
    'swm/HopperDMControl-v0': {
        'agent.foot_density': [750.0],
        'gravity.z': [-7.5],
    },
    'swm/WalkerDMControl-v0': {
        'agent.left_foot_density': [1250.0],
        'floor.rotation_y': [0.125],
    },
    'swm/HumanoidDMControl-v0': {'agent.torso_density': [1250.0]},
    'swm/QuadrupedDMControl-v0': {
        'agent.torso_density': [750.0],
        'gravity.z': [-12.5],
    },
    'swm/BallInCupDMControl-v0': {
        'ball.size': [0.03125],
        'agent.density': [1250.0],
    },
    'swm/FingerDMControl-v0': {
        'spinner.friction': [0.25],
        'spinner.density': [750.0],
    },
    'swm/ManipulatorDMControl-v0': {'agent.hand_density': [1250.0]},
}
# Leaves that changed nothing in the old wrappers, with values that are not
# their defaults.
DEAD = {
    'swm/AcrobotDMControl-v0': {
        'agent.upper_arm_density': [1400.0],
        'agent.lower_arm_density': [600.0],
        'agent.upper_arm_locked': 0,
    },
    'swm/PendulumDMControl-v0': {
        'agent.pole_density': [1400.0],
        'agent.mass_density': [600.0],
        'agent.mass_shape': 0,
    },
    'swm/CartpoleDMControl-v0': {
        'agent.pole_density': [1400.0],
        'agent.cart_shape': 0,
    },
    'swm/ReacherDMControl-v0': {'agent.finger_locked': 0},
    'swm/CheetahDMControl-v0': {'agent.back_foot_locked': 0},
    'swm/HopperDMControl-v0': {'agent.foot_locked': 0},
    'swm/WalkerDMControl-v0': {'agent.right_knee_locked': 0},
    'swm/HumanoidDMControl-v0': {'agent.left_knee_locked': 0},
    'swm/QuadrupedDMControl-v0': {'agent.knee_back_left_locked': 0},
    'swm/ManipulatorDMControl-v0': {'agent.upper_arm_length': [1400.0]},
}
# Bound of the raw frame MSE (uint8 scale) against the old renderer at 224,
# from the same states.
FRAME_MSE = {
    'swm/AcrobotDMControl-v0': 4.0,
    'swm/PendulumDMControl-v0': 6.0,
    'swm/CartpoleDMControl-v0': 4.0,
    'swm/ReacherDMControl-v0': 4.0,
    'swm/CheetahDMControl-v0': 8.0,
    'swm/HopperDMControl-v0': 6.0,
    'swm/WalkerDMControl-v0': 12.0,
    'swm/HumanoidDMControl-v0': 15.0,
    'swm/QuadrupedDMControl-v0': 15.0,
    'swm/BallInCupDMControl-v0': 5.0,
    'swm/FingerDMControl-v0': 10.0,
    'swm/ManipulatorDMControl-v0': 11.0,
}
INFO = ('success', 'qpos', 'qvel', 'score')
DATA = Path(__file__).parent / 'data'


def _spec(env_id):
    return RECORDS[env_id].adapter.spec


def _wrapper(env_id):
    module, name = WRAPPERS[env_id].split('.')
    return getattr(getattr(legacy, module), name)


@functools.cache
def _import_legacy():
    import importlib

    for path in WRAPPERS.values():
        importlib.import_module(f'{legacy.__name__}.{path.split(".")[0]}')


def _old_id(env_id):
    _import_legacy()
    old = env_id.replace('swm/', 'swm-test/Old')
    if old not in gym.registry:
        gym.register(id=old, entry_point=_wrapper(env_id))
    return old


def _old(env_id, **kwargs):
    _import_legacy()
    return _wrapper(env_id)(**kwargs)


def _same_info(info, old, t):
    for key, value in old.items():
        if key == 'env_name':
            assert info[key] == value
            continue
        np.testing.assert_array_equal(info[key], value, err_msg=f'{key} {t}')


def test_records():
    import stable_envs as snv

    for env_id in IDS:
        assert gym.spec(env_id).entry_point.endswith('snv:SnvEnv')
        record, spec = RECORDS[env_id], _spec(env_id)
        assert {record.cls, *spec.tasks.values()} <= set(snv.list_envs())
        light = spec.leaves['light.intensity']
        base = getattr(snv, record.cls)._pristine()['light_diffuse']
        assert light.to_snv(1.0) == pytest.approx(1 / float(base[0][0]))


@pytest.mark.parametrize('env_id', IDS)
def test_every_task_class_has_the_leaves(env_id):
    spec = _spec(env_id)
    for task in spec.tasks or [None]:
        kwargs = {} if task is None else {'task': task}
        pool = SnvPool(env_id, num_envs=1, **kwargs)
        leaves = pool.adapter.variation.leaves
        paths = {p for leaf in leaves.values() for p in leaf.paths}
        assert paths <= set(pool.env.variation_names), task
        for name in spec.dead.get(pool.cls, ()):
            assert not leaves[name].paths, (task, name)
        pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_variation_space_keeps_the_swm_leaves(env_id):
    pool = SnvPool(env_id, num_envs=1)
    old = _old(env_id)
    new_space, old_space = pool.variation_space, old.variation_space
    assert isinstance(new_space, swm.spaces.Dict)
    assert sorted(new_space.names()) == sorted(old_space.names())
    for name in old_space.names():
        a = swm.utils.get_in(new_space, name.split('.'))
        b = swm.utils.get_in(old_space, name.split('.'))
        assert type(a).__name__ == type(b).__name__, name
        if hasattr(b, 'n'):
            assert a.n == b.n and a.init_value == b.init_value, name
            continue
        assert a.dtype == b.dtype and a.shape == b.shape, name
        np.testing.assert_array_equal(a.low, b.low, err_msg=name)
        np.testing.assert_array_equal(a.high, b.high, err_msg=name)
        np.testing.assert_array_equal(a.init_value, b.init_value, name)
    pool.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_gym_make_matches_the_old_env(env_id):
    env = gym.make(env_id)
    old = gym.make(_old_id(env_id))
    assert env.observation_space == old.observation_space
    assert env.action_space == old.action_space
    obs, info = env.reset(seed=3)
    old_obs, old_info = old.reset(seed=3)
    assert env.render().shape == (224, 224, 3)
    np.testing.assert_array_equal(obs, old_obs)
    assert set(info) == set(old_info)
    _same_info(info, old_info, 0)
    for t, action in enumerate(actions(env, 30), 1):
        obs, reward, terminated, truncated, info = env.step(action)
        old_obs, old_reward, *flags, old_info = old.step(action)
        np.testing.assert_array_equal(obs, old_obs, err_msg=str(t))
        assert reward == old_reward, t
        assert [terminated, truncated] == flags, t
        _same_info(info, old_info, t)
    env.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_info_columns_match_the_old_env(env_id):
    new = swm.World(env_id, num_envs=2, image_shape=(16, 16))
    old = swm.World(_old_id(env_id), num_envs=2, image_shape=(16, 16))
    for world in (new, old):
        world.envs.reset(seed=0)
        action = np.zeros(world.envs.action_space.shape)
        world.infos = world.envs.step(action)[-1]
    assert set(new.infos) == set(old.infos)
    for key in old.infos:
        if key == 'env_name':
            assert new.infos[key] == old.infos[key]
            continue
        assert np.shape(new.infos[key]) == np.shape(old.infos[key]), key
        assert new.infos[key].dtype == old.infos[key].dtype, key
    new.close()
    old.close()


def _pool_rollout(pool, acts, **reset):
    _, infos = pool.reset(**reset)
    keys = ('observation', *INFO)
    out = [{k: np.copy(infos[k][:, 0]) for k in keys}]
    for action in acts:
        _, reward, terminated, truncated, infos = pool.step(action)
        out.append({k: np.copy(infos[k][:, 0]) for k in keys})
        out[-1].update(
            reward=np.copy(infos['reward'][:, 0]),
            terminated=terminated.copy(),
        )
    return out


def _old_rollout(envs, acts, seed, options=None):
    rows = [
        list(e.reset(seed=seed + i, options=options))
        for i, e in enumerate(envs)
    ]
    out = [
        {
            'observation': np.stack([o for o, _ in rows]),
            **{k: np.stack([i[k] for _, i in rows]) for k in INFO},
        }
    ]
    for action in acts:
        steps = [e.step(a) for e, a in zip(envs, action)]
        out.append(
            {
                'observation': np.stack([s[0] for s in steps]),
                **{k: np.stack([s[4][k] for s in steps]) for k in INFO},
                'reward': np.array([s[1] for s in steps], np.float64),
                'terminated': np.array([s[2] for s in steps]),
            }
        )
    return out


def _assert_same(new, old, exact=True):
    for t, (a, b) in enumerate(zip(new, old, strict=True)):
        for key in b:
            if exact or key == 'terminated':
                np.testing.assert_array_equal(a[key], b[key], f'{key} {t}')
            else:
                np.testing.assert_allclose(
                    a[key], b[key], rtol=1e-5, atol=1e-6, err_msg=f'{key} {t}'
                )


def _same(a, b, exact, msg):
    if exact:
        np.testing.assert_array_equal(a, b, err_msg=msg)
    else:
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12, err_msg=msg)


@pytest.mark.parametrize('physics', [False, True], ids=['default', 'physics'])
@pytest.mark.parametrize('env_id', IDS)
def test_same_state_rollout_matches_the_old_env(env_id, physics):
    """Each step writes the new ``qpos`` and ``qvel`` into the old env and
    steps both with the same action, for 200 steps, at the default leaves
    and at the physics values of ``PHYSICS``."""
    n = 2
    options = {'variation_values': PHYSICS[env_id]} if physics else None
    exact = not physics
    pool = SnvPool(env_id, num_envs=n)
    old = [_old(env_id) for _ in range(n)]
    _, infos = pool.reset(seed=11, options=options)
    for i, env in enumerate(old):
        obs, _ = env.reset(seed=11 + i, options=options)
        _same(infos['observation'][i, 0], obs, exact, 'reset')
    if physics:
        values = pool.variation_values()
        for name, value in PHYSICS[env_id].items():
            np.testing.assert_array_equal(values[name][:, 0], value[0])
            state = pool.state[f'physics.{name}']
            np.testing.assert_array_equal(state.numpy().reshape(n), value[0])
    contact = False
    for t, action in enumerate(actions(pool, STEPS, 12), 1):
        for i, env in enumerate(old):
            env.set_state(infos['qpos'][i, 0], infos['qvel'][i, 0])
        _, reward, terminated, _, infos = pool.step(action)
        for i, env in enumerate(old):
            obs, old_reward, old_terminated, _, info = env.step(action[i])
            _same(infos['observation'][i, 0], obs, exact, f'{t} {i}')
            _same(infos['reward'][i, 0], old_reward, exact, f'reward {t}')
            assert bool(terminated[i]) == old_terminated, (t, i)
            for key in ('qpos', 'qvel', 'success'):
                _same(infos[key][i, 0], info[key], exact, f'{key} {t} {i}')
            contact |= env.env.physics.data.ncon > 0
    if env_id in CONTACT:
        assert contact
    pool.close()
    for env in old:
        env.close()


@pytest.mark.parametrize('env_id', sorted(DEAD))
def test_dead_leaves_change_no_dynamics(env_id):
    """The leaves that the old wrappers did not apply leave the physics
    as it is, in stable-envs and in the old wrapper."""
    options = {'variation_values': DEAD[env_id]}
    pool = SnvPool(env_id, num_envs=2)
    acts = actions(pool, 100, 4)
    base = _pool_rollout(pool, acts, seed=5)
    dead = _pool_rollout(pool, acts, seed=5, options=options)
    pool.close()
    _assert_same(dead, base)
    old = [_old(env_id) for _ in range(2)]
    _assert_same(dead, _old_rollout(old, acts, 5, options))
    for env in old:
        env.close()


TASKS = [
    (env_id, task)
    for env_id in IDS
    for task in _spec(env_id).tasks
    if task != 'qpos_match'
]


@pytest.mark.parametrize(('env_id', 'task'), TASKS)
def test_tasks_match_the_old_env(env_id, task):
    pool = SnvPool(env_id, num_envs=1, task=task)
    old = [_old(env_id, task=task)]
    assert pool.single_observation_space == old[0].observation_space
    acts = actions(pool, 50, seed=3)
    _assert_same(
        _pool_rollout(pool, acts, seed=4),
        _old_rollout(old, acts, 4),
    )
    pool.close()
    old[0].close()


def _reset_context(env):
    """The old env, with a ``set_state`` that starts from a zero warm start,
    as dm_control's ``physics.reset_context()`` does. The old ``set_state``
    kept the warm start of the reset, which the stabilising steps of some
    tasks (such as Cheetah) leave nonzero."""
    set_state = env.set_state

    def start(qpos, qvel):
        env.env.physics.data.qacc_warmstart[:] = 0
        set_state(qpos, qvel)

    env.set_state = start
    return env


@pytest.mark.parametrize('env_id', SHORT + ['swm/QuadrupedDMControl-v0'])
def test_state_option_matches_the_old_env(env_id):
    old = _old(env_id)
    old.reset(seed=0)
    for _ in range(10):
        old.step(old.action_space.sample())
    state = np.concatenate([old.info['qpos'], old.info['qvel']])
    options = {'state': state}
    pool = SnvPool(env_id, num_envs=2)
    acts = actions(pool, 50, seed=5)
    new = _pool_rollout(pool, acts, seed=6, options=options)
    ref = _old_rollout(
        [_reset_context(old), _reset_context(_old(env_id))],
        acts,
        6,
        options,
    )
    if env_id == 'swm/QuadrupedDMControl-v0':
        # The accelerometer and force-torque values of the first
        # observation differ after a state reset; the later steps are equal.
        keep = np.r_[0:48, 51:54]
        new[0]['observation'] = new[0]['observation'][:, keep]
        ref[0]['observation'] = ref[0]['observation'][:, keep]
    _assert_same(new, ref)
    per_env = np.stack([state, state * 0.5])
    _, infos = pool.reset(seed=6, options={'state': per_env})
    nq = len(old.info['qpos'])
    np.testing.assert_array_equal(infos['qpos'][:, 0], per_env[:, :nq])
    np.testing.assert_array_equal(infos['qvel'][:, 0], per_env[:, nq:])
    with pytest.raises(ValueError, match='state option'):
        pool.reset(options={'state': state[:-1]})
    pool.close()


def test_ball_in_cup_success_matches_the_old_env():
    env_id = 'swm/BallInCupDMControl-v0'
    ref = _old(env_id)
    ref.reset(seed=0)
    physics = ref.env.physics
    qpos = physics.data.qpos.copy()
    qpos[2:] += physics.ball_to_target()
    state = np.concatenate([qpos, np.zeros(physics.model.nv)])
    options = {'state': state}
    pool = SnvPool(env_id, num_envs=2)
    old = [ref, _old(env_id)]
    acts = [a * 0.1 for a in actions(pool, 40, seed=9)]
    new = _pool_rollout(pool, acts, seed=9, options=options)
    _assert_same(new, _old_rollout(old, acts, 9, options))
    assert any((r['success'] == 1.0).any() for r in new[1:])
    pool.close()
    for env in old:
        env.close()


def test_qpos_match_target_matches_the_old_env():
    env_id = 'swm/ReacherDMControl-v0'
    pool = SnvPool(env_id, num_envs=2, task='qpos_match')
    old = [_old(env_id, task='qpos_match') for _ in range(2)]
    _, infos = pool.reset(seed=7)
    target = infos['qpos'][0, 0]
    acts = actions(pool, 60, seed=7)
    options = {'target_qpos': target}

    def without_success(rollout):
        return [
            {k: v for k, v in r.items() if k != 'success'} for r in rollout
        ]

    a = _pool_rollout(pool, acts, seed=7, options=options)
    b = _old_rollout(old, acts, 7, options)
    _assert_same(without_success(a), without_success(b))
    assert a[1]['terminated'][0] and a[1]['success'][0] == 1.0
    # A reset without the option keeps each row's target.
    _assert_same(
        without_success(_pool_rollout(pool, acts, seed=8)),
        without_success(_old_rollout(old, acts, 8)),
    )
    targets = np.array([[0.1, -0.2], [0.3, 0.4]])
    pool.reset(seed=8, options={'target_qpos': targets})
    np.testing.assert_array_equal(
        pool.state['task.target_qpos'].numpy(), targets
    )
    pool.close()


@pytest.mark.parametrize('env_id', SHORT)
def test_sampled_variation(env_id):
    world = swm.World(env_id, num_envs=4, image_shape=(16, 16))
    world.reset(seed=0, options={'variation': ['all']})
    space = world.envs.variation_space
    values = world.envs.variation_values()
    actions = np.zeros(world.envs.action_space.shape)
    for _ in range(5):
        world.infos = world.envs.step(actions)[-1]
    for name in space.names():
        leaf = swm.utils.get_in(space, name.split('.'))
        value = values[name]
        np.testing.assert_array_equal(
            world.infos[f'variation.{name}'][:, 0], value
        )
        assert all(leaf.contains(v) for v in value), name
        assert len(np.unique(value, axis=0)) > 1, name
    np.testing.assert_allclose(
        world.envs.state['physics.gravity.z'].numpy().reshape(4),
        values['gravity.z'][:, 0],
    )
    np.testing.assert_allclose(
        world.envs.installed_leaf('material.self').cpu().numpy(),
        values['agent.color'],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        world.envs.installed_leaf('floor.color').cpu().numpy(),
        values['floor.color'].reshape(4, 6),
        rtol=1e-6,
    )
    world.reset(seed=0)
    for name in space.names():
        leaf = swm.utils.get_in(space, name.split('.'))
        np.testing.assert_array_equal(
            world.envs.variation_values()[name], [leaf.init_value] * 4
        )
    world.close()


def test_init_value_sets_the_defaults():
    pool = SnvPool(
        'swm/CheetahDMControl-v0',
        num_envs=2,
        init_value={'gravity.z': [-12.5], 'agent.color': [0.1, 0.2, 0.3]},
    )
    pool.reset(seed=0)
    np.testing.assert_allclose(
        pool.state['physics.gravity.z'].numpy().reshape(2), -12.5
    )
    np.testing.assert_allclose(
        pool.installed_leaf('material.self').cpu().numpy(),
        [[0.1, 0.2, 0.3]] * 2,
        1e-6,
    )
    pool.close()


def test_light_intensity_scales_the_model_light():
    pool = SnvPool('swm/FingerDMControl-v0', num_envs=2)
    pool.reset(options={'variation_values': {'light.intensity': [0.3]}})
    scale = pool.installed_leaf('light.diffuse_scale').cpu().numpy()
    np.testing.assert_allclose(scale, 0.5, rtol=1e-6)
    pool.close()


def test_dead_leaves_change_no_frame():
    pool = SnvPool('swm/AcrobotDMControl-v0', num_envs=1, image_shape=(64, 64))
    _, infos = pool.reset(seed=0)
    frame = infos['pixels'].copy()
    dead = {
        **DEAD['swm/AcrobotDMControl-v0'],
        'target.color': [0.1, 0.9, 0.1],
        'target.shape': 0,
    }
    _, infos = pool.reset(seed=0, options={'variation_values': dead})
    np.testing.assert_array_equal(infos['pixels'], frame)
    np.testing.assert_array_equal(
        pool.variation_values()['target.color'], [[0.1, 0.9, 0.1]]
    )
    pool.close()


def test_values_out_of_the_space_raise():
    pool = SnvPool('swm/CheetahDMControl-v0', num_envs=1)
    with pytest.raises(ValueError, match='out of the variation space'):
        pool.reset(options={'variation_values': {'light.intensity': [1.5]}})
    with pytest.raises(ValueError, match='no variation leaves'):
        pool.reset(options={'variation_values': {'material.grid': [1, 1, 1]}})
    pool.close()


def test_constructor_arguments():
    env = gym.make(
        'swm/CheetahDMControl-v0',
        task='flip',
        seed=3,
        environment_kwargs={'n_sub_steps': 4},
    )
    assert env.unwrapped._pool.cls == 'DMCCheetahFlip'
    env.close()
    pool = SnvPool('swm/FingerDMControl-v0', num_envs=1, task='spin')
    assert pool.single_observation_space.shape == (9,)
    pool.close()
    SnvPool('swm/CheetahDMControl-v0', num_envs=1, seed=None).close()
    with pytest.raises(ValueError, match='task'):
        SnvPool('swm/CheetahDMControl-v0', num_envs=1, task='swim')
    with pytest.raises(TypeError, match='task'):
        SnvPool('swm/AcrobotDMControl-v0', num_envs=1, task='swingup')
    with pytest.raises(NotImplementedError, match='rgb_array'):
        SnvPool('swm/CheetahDMControl-v0', num_envs=1, render_mode='human')


@pytest.mark.parametrize('env_id', SHORT)
def test_frames(env_id):
    pool = SnvPool(env_id, num_envs=2, image_shape=(48, 32))
    _, infos = pool.reset(seed=0)
    assert pool.env.frame_spec.shape[:2] == (224, 224)
    assert infos['pixels'].shape == (2, 1, 48, 32, 3)
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_frame_mse_against_the_old_renderer(env_id):
    """Raw MSE of the 224x224 frames of the same states, over 30 steps."""
    n = 2
    pool = SnvPool(env_id, num_envs=n)
    old = [_old(env_id) for _ in range(n)]
    pool.reset(seed=0)
    for i, env in enumerate(old):
        env.reset(seed=i)
    errors = []
    for action in actions(pool, 30, seed=2):
        frames = pool.frames(np.arange(n)).cpu().numpy()
        for i, env in enumerate(old):
            errors.append(mse(frames[i], env.render()))
        pool.step(action)
        for env, a in zip(old, action):
            env.step(a)
    assert np.mean(errors) < FRAME_MSE[env_id]
    pool.close()
    for env in old:
        env.close()


def test_legacy_path_reads_the_state():
    world = swm.World(
        'swm/CheetahDMControl-v0', num_envs=2, image_shape=(8, 8)
    )
    world.reset(seed=0, options={'variation': ['all']})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        env = world.envs.envs[1].unwrapped
        np.testing.assert_array_equal(
            env.variation_space['agent']['color'].value,
            world.envs.variation_values()['agent.color'][1],
        )
        np.testing.assert_array_equal(env.qpos, world.infos['qpos'][1, 0])
        with pytest.raises(NotImplementedError):
            env.set_target_qpos([0.0, 0.0])
    world.close()


def test_old_import_paths():
    import importlib

    from stable_worldmodel.envs.snv import SnvEnv
    from stable_worldmodel.policy import DMCExpert, DMCExpertPolicy

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        from stable_worldmodel.envs.dmcontrol import ExpertPolicy, cheetah
        from stable_worldmodel.envs.dmcontrol import expert_policy
        from stable_worldmodel.envs.dmcontrol import acrobot, dmcontrol
    assert ExpertPolicy is DMCExpert
    assert issubclass(DMCExpertPolicy, DMCExpert)
    assert dmcontrol.DMControlWrapper is SnvEnv
    for module in (cheetah, acrobot, dmcontrol, expert_policy):
        with pytest.warns(DeprecationWarning, match='deprecated'):
            importlib.reload(module)
    with pytest.warns(DeprecationWarning, match='deprecated'):
        env = cheetah.CheetahDMControlWrapper(task='flip')
    assert isinstance(env, SnvEnv)
    assert env._pool.cls == 'DMCCheetahFlip'
    env.close()
    with pytest.warns(DeprecationWarning, match='deprecated'):
        env = cheetah.CheetahDMControlWrapper('run-backward', 3)
    assert env._pool.cls == 'DMCCheetahRunBackward'
    env.close()
    with pytest.warns(DeprecationWarning, match='deprecated'):
        env = acrobot.AcrobotDMControlWrapper(None, None, 'rgb_array')
    assert env.render_mode == 'rgb_array'
    env.close()


def _qpos(env_id, episode, t):
    nq = {'swm/ReacherDMControl-v0': 2, 'swm/CheetahDMControl-v0': 9}
    return 0.05 * episode + 0.01 * t + 0.02 * np.arange(nq[env_id])


def _row(env_id, episode, t):
    """A step of a DM Control dataset, with ``qpos`` and ``qvel``."""
    qpos = _qpos(env_id, episode, t)
    return {'qpos': qpos, 'qvel': -0.5 * qpos, 'seed': 100 + episode}


@pytest.mark.parametrize(
    ('env_id', 'task'),
    [
        ('swm/ReacherDMControl-v0', 'qpos_match'),
        ('swm/CheetahDMControl-v0', None),
    ],
)
def test_dataset_evaluation_with_several_envs(env_id, task):
    """The ``set_state`` and ``set_target_qpos`` calls of
    ``scripts/plan/config/reacher.yaml``, as reset options."""
    n = 3
    kwargs = {} if task is None else {'task': task}
    world = swm.World(
        env_id, num_envs=n, image_shape=(16, 16), max_episode_steps=4, **kwargs
    )
    world.set_policy(swm.policy.RandomPolicy(seed=0))
    seen = {}
    reset = world.reset

    def spy(seed=None, options=None):
        reset(seed=seed, options=options)
        seen['qpos'] = world.infos['qpos'][:, 0].copy()
        seen['qvel'] = world.infos['qvel'][:, 0].copy()
        seen['observation'] = world.infos['observation'][:, 0].copy()
        if task == 'qpos_match':
            seen['target'] = world.envs.state['task.target_qpos'].numpy()

    world.reset = spy
    episodes, starts = [2, 0, 1], [0, 1, 0]
    results = world.evaluate(
        dataset=FakeDataset(functools.partial(_row, env_id)),
        episodes_idx=episodes,
        start_steps=starts,
        goal_offset=2,
        eval_budget=2,
    )
    init = np.stack([_qpos(env_id, e, t) for e, t in zip(episodes, starts)])
    goal = np.stack(
        [_qpos(env_id, e, t + 2) for e, t in zip(episodes, starts)]
    )
    np.testing.assert_array_equal(seen['qpos'], init)
    np.testing.assert_array_equal(seen['qvel'], -0.5 * init)
    for i in range(n):
        old = _old(env_id, **kwargs)
        old.reset(seed=100 + episodes[i])
        old.set_state(init[i], -0.5 * init[i])
        if task == 'qpos_match':
            old.set_target_qpos(goal[i])
        obs = old._obs_to_array(old.env.task.get_observation(old.env.physics))
        np.testing.assert_array_equal(seen['observation'][i], obs)
        old.close()
    if task == 'qpos_match':
        np.testing.assert_array_equal(seen['target'], goal)
    assert results['episode_successes'].shape == (n,)
    world.close()


def test_dmc_expert_gives_the_recorded_actions(tmp_path):
    """``data/dmc_expert.npz`` holds a small Cartpole SAC policy, its
    normalization statistics, and 200 steps of 3 envs: the observations and
    the actions of the old expert, with ``torch.manual_seed(t)`` before step
    ``t``. The expert reads the same observations from ``policy.state``."""
    sb3 = pytest.importorskip('stable_baselines3')
    from stable_baselines3.common.vec_env import DummyVecEnv

    from stable_worldmodel.policy import DMCExpert

    data = np.load(DATA / 'dmc_expert.npz')
    venv = DummyVecEnv([lambda: gym.make('swm/CartpoleDMControl-v0')])
    model = sb3.SAC('MlpPolicy', venv, policy_kwargs={'net_arch': [16]})
    model.policy.load_state_dict(
        {
            k: torch.as_tensor(data[f'policy.{k}'])
            for k in model.policy.state_dict()
        }
    )
    model.save(tmp_path / 'sac.zip')
    venv.close()
    rms = types.SimpleNamespace(mean=data['mean'], var=data['var'])
    with open(tmp_path / 'stats.pkl', 'wb') as f:
        pickle.dump(types.SimpleNamespace(obs_rms=rms), f)

    expert = DMCExpert(
        str(tmp_path / 'sac.zip'),
        str(tmp_path / 'stats.pkl'),
        noise_std=0.1,
        seed=3,
    )
    env = types.SimpleNamespace(state=None)
    expert.set_env(env)
    for t, (obs, expected) in enumerate(
        zip(data['observation'], data['action'], strict=True)
    ):
        env.state = types.SimpleNamespace(observation=torch.from_numpy(obs))
        torch.manual_seed(t)
        action = expert.get_action({})
        assert action.dtype == expected.dtype
        np.testing.assert_allclose(action, expected, atol=1e-6, err_msg=t)
