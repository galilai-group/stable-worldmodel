"""DM Control ids on stable-envs against the SWM wrappers they replace.

The old wrappers (``legacy/dmcontrol``) step dm_control, so they are the
reference for observations, rewards, flags, info columns, variation spaces
and frames.
"""

import functools
import warnings

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.envs.snv import RECORDS
from stable_worldmodel.world import SnvPool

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


def _actions(space, steps, seed=0):
    space.seed(seed)
    return [space.sample() for _ in range(steps)]


def _mse(a, b):
    return float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())


def _snv_leaf(pool, path):
    """``(num_envs, width)`` values of a stable-envs variation leaf."""
    layout = {p: (o, w) for p, o, w in pool.env.variation_space.flat_layout()}
    offset, width = layout[path]
    return pool.env.get_variation()[:, offset : offset + width].cpu().numpy()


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
    for t, action in enumerate(_actions(env.action_space, 30), 1):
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


def _pool_rollout(pool, actions, **reset):
    _, infos = pool.reset(**reset)
    keys = ('observation', *INFO)
    out = [{k: np.copy(infos[k][:, 0]) for k in keys}]
    for action in actions:
        _, reward, terminated, truncated, infos = pool.step(action)
        out.append({k: np.copy(infos[k][:, 0]) for k in keys})
        out[-1].update(
            reward=np.copy(infos['reward'][:, 0]),
            terminated=terminated.copy(),
        )
    return out


def _old_rollout(envs, actions, seed, options=None):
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
    for action in actions:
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
    for t, action in enumerate(_actions(pool.action_space, STEPS, 12), 1):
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
    actions = _actions(pool.action_space, 100, 4)
    base = _pool_rollout(pool, actions, seed=5)
    dead = _pool_rollout(pool, actions, seed=5, options=options)
    pool.close()
    _assert_same(dead, base)
    old = [_old(env_id) for _ in range(2)]
    _assert_same(dead, _old_rollout(old, actions, 5, options))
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
    actions = _actions(pool.action_space, 50, seed=3)
    _assert_same(
        _pool_rollout(pool, actions, seed=4),
        _old_rollout(old, actions, 4),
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
    actions = _actions(pool.action_space, 50, seed=5)
    new = _pool_rollout(pool, actions, seed=6, options=options)
    ref = _old_rollout(
        [_reset_context(old), _reset_context(_old(env_id))],
        actions,
        6,
        options,
    )
    if env_id == 'swm/QuadrupedDMControl-v0':
        # The accelerometer and force-torque sensors of the reset
        # observation; see the description of the PR.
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
    actions = [a * 0.1 for a in _actions(pool.action_space, 40, seed=9)]
    new = _pool_rollout(pool, actions, seed=9, options=options)
    _assert_same(new, _old_rollout(old, actions, 9, options))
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
    actions = _actions(pool.action_space, 60, seed=7)
    options = {'target_qpos': target}

    def without_success(rollout):
        return [
            {k: v for k, v in r.items() if k != 'success'} for r in rollout
        ]

    a = _pool_rollout(pool, actions, seed=7, options=options)
    b = _old_rollout(old, actions, 7, options)
    _assert_same(without_success(a), without_success(b))
    assert a[1]['terminated'][0] and a[1]['success'][0] == 1.0
    # A reset without the option keeps each row's target.
    _assert_same(
        without_success(_pool_rollout(pool, actions, seed=8)),
        without_success(_old_rollout(old, actions, 8)),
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
        _snv_leaf(world.envs, 'material.self'),
        values['agent.color'],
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
        _snv_leaf(pool, 'material.self'), [[0.1, 0.2, 0.3]] * 2, 1e-6
    )
    pool.close()


def test_light_intensity_scales_the_model_light():
    pool = SnvPool('swm/FingerDMControl-v0', num_envs=2)
    pool.reset(options={'variation_values': {'light.intensity': [0.3]}})
    scale = _snv_leaf(pool, 'light.diffuse_scale')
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
def test_partial_reset_starts_the_seeded_episode(env_id):
    options = {'variation': ['all']}
    pool = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    _, infos = pool.reset(seed=10, options=options)
    before = {k: np.copy(v) for k, v in infos.items() if k != 'env_name'}
    _, infos = pool.reset(
        seed=[None, 21, None], options=options, mask=np.array([0, 1, 0])
    )
    after = {k: np.copy(v) for k, v in infos.items() if k != 'env_name'}
    fresh = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    _, infos = fresh.reset(seed=20, options=options)
    for key in after:
        if key in ('id', 'render_time'):
            continue
        np.testing.assert_array_equal(
            after[key][[0, 2]], before[key][[0, 2]], err_msg=key
        )
        np.testing.assert_array_equal(after[key][1], infos[key][1], key)
    pool.close()
    fresh.close()


@pytest.mark.parametrize('env_id', SHORT)
def test_masked_step_holds_the_other_envs(env_id):
    pool = SnvPool(env_id, num_envs=3)
    pool.reset(seed=0)
    actions = _actions(pool.action_space, 2)
    pool.step(actions[0])
    held = {k: np.copy(v) for k, v in pool._infos.items() if k != 'env_name'}
    mask = np.array([True, False, True])
    _, reward, terminated, truncated, infos = pool.step(actions[1], mask=mask)
    assert reward[1] == 0 and not terminated[1] and not truncated[1]
    for key, value in held.items():
        np.testing.assert_array_equal(infos[key][1], value[1], err_msg=key)
    pool.close()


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
    for action in _actions(pool.action_space, 30, seed=2):
        frames = pool.frames(np.arange(n)).cpu().numpy()
        for i, env in enumerate(old):
            errors.append(_mse(frames[i], env.render()))
        pool.step(action)
        for env, a in zip(old, action):
            env.step(a)
    mse = float(np.mean(errors))
    print(f'frame MSE {env_id}: {mse:.3f}')
    assert mse < FRAME_MSE[env_id]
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
    from stable_worldmodel.policy import DMCExpertPolicy

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        from stable_worldmodel.envs.dmcontrol import ExpertPolicy, cheetah
        from stable_worldmodel.envs.dmcontrol import expert_policy
        from stable_worldmodel.envs.dmcontrol import acrobot, dmcontrol
    assert ExpertPolicy is DMCExpertPolicy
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


def test_collect_round_trip(tmp_path):
    world = swm.World(
        'swm/CartpoleDMControl-v0',
        num_envs=2,
        image_shape=(32, 32),
        max_episode_steps=5,
    )
    world.set_policy(swm.policy.RandomPolicy(seed=0))
    world.collect(
        tmp_path / 'cartpole.lance', episodes=3, seed=0, progress=False
    )
    world.close()
    ds = swm.data.load_dataset(str(tmp_path / 'cartpole.lance'))
    ep = ds.load_episode(0)
    assert tuple(ep['pixels'].shape[1:]) == (3, 32, 32)
    assert tuple(ep['observation'].shape[1:]) == (5,)


def _qpos(env_id, episode, t):
    nq = {'swm/ReacherDMControl-v0': 2, 'swm/CheetahDMControl-v0': 9}
    return 0.05 * episode + 0.01 * t + 0.02 * np.arange(nq[env_id])


class _Dataset:
    """Episodes with the ``qpos`` and ``qvel`` columns of a DM Control
    dataset."""

    column_names = ['pixels', 'qpos', 'qvel', 'action', 'seed']

    def __init__(self, env_id):
        self.env_id = env_id

    def load_chunk(self, episodes, start, end):
        import torch

        out = []
        for e, s0, s1 in zip(episodes, start, end, strict=True):
            steps = range(int(s0), int(s1))
            qpos = np.stack([_qpos(self.env_id, int(e), t) for t in steps])
            out.append(
                {
                    'pixels': torch.zeros(
                        len(steps), 3, 16, 16, dtype=torch.uint8
                    ),
                    'qpos': qpos,
                    'qvel': -0.5 * qpos,
                    'action': np.zeros((len(steps), 2), np.float32),
                    'seed': np.full(len(steps), 100 + int(e)),
                }
            )
        return out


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
        dataset=_Dataset(env_id),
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


@pytest.mark.xfail(
    raises=AttributeError,
    strict=True,
    reason='core: after the first reset, the state router does not read '
    'the info columns (StateRouter gets a new empty dict for the empty '
    '_last_columns)',
)
def test_dmc_expert_gives_the_old_actions(tmp_path):
    import pickle

    import torch

    sb3 = pytest.importorskip('stable_baselines3')
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from stable_worldmodel.policy import DMCExpertPolicy

    from .legacy.dmc_expert import ExpertPolicy as LegacyDMCExpert

    env_id = 'swm/CartpoleDMControl-v0'
    venv = VecNormalize(DummyVecEnv([lambda: gym.make(env_id)]))
    venv.reset()
    for _ in range(5):
        venv.step(np.zeros((1, *venv.action_space.shape)))
    model = sb3.SAC(
        'MlpPolicy', venv, policy_kwargs={'net_arch': [16]}, seed=0
    )
    model.save(tmp_path / 'sac.zip')
    venv.venv = None
    with open(tmp_path / 'stats.pkl', 'wb') as f:
        pickle.dump(venv, f)
    ckpt, stats = str(tmp_path / 'sac.zip'), str(tmp_path / 'stats.pkl')

    new = DMCExpertPolicy(ckpt, stats, noise_std=0.1, seed=3)
    old = LegacyDMCExpert(ckpt, stats, noise_std=0.1, seed=3)
    world = swm.World(env_id, num_envs=4, image_shape=(8, 8))
    new.set_env(world.envs)
    old.set_env(world.envs)
    _, infos = world.envs.reset(seed=0)
    for t in range(20):
        torch.manual_seed(t)
        action = new.get_action(infos)
        torch.manual_seed(t)
        expected = old.get_action(infos)
        assert action.dtype == expected.dtype
        np.testing.assert_array_equal(action, expected)
        _, _, _, _, infos = world.envs.step(action)
    world.close()
