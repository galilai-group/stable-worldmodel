"""DM Control ids on stable-envs against the SWM wrappers they replace.

The old wrappers (``legacy/dmcontrol``) step dm_control, so they are the
reference for observations, rewards, flags, info columns and variation
spaces.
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
INFO = ('success', 'qpos', 'qvel', 'score')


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


def _same_info(info, old, t, exact=True):
    for key, value in old.items():
        if key == 'env_name':
            assert info[key] == value
            continue
        if key == 'finger_pos':
            # stable-envs gives the target and the fingertip-to-target
            # vector; their difference can be one ulp from the position.
            np.testing.assert_allclose(info[key], value, rtol=0, atol=1e-15)
        elif exact:
            np.testing.assert_array_equal(
                info[key], value, err_msg=f'{key} {t}'
            )
        else:
            np.testing.assert_allclose(
                info[key], value, rtol=1e-5, atol=1e-6, err_msg=f'{key} {t}'
            )


def test_records():
    import stable_envs as snv

    for env_id in IDS:
        assert gym.spec(env_id).entry_point.endswith('snv:SnvEnv')
        record = RECORDS[env_id]
        assert {record.cls, *record.tasks.values()} <= set(snv.list_envs())
        for name, leaf in record.leaves.items():
            if name == 'light.intensity':
                base = getattr(snv, record.cls)._pristine()['light_diffuse']
                assert leaf.scale == pytest.approx(1 / float(base[0][0]))


@pytest.mark.parametrize('env_id', IDS)
def test_every_task_class_has_the_leaves(env_id):
    record = RECORDS[env_id]
    for task in record.tasks or [None]:
        kwargs = {} if task is None else {'task': task}
        pool = SnvPool(env_id, num_envs=1, **kwargs)
        dead = record.untargeted.get(pool.cls, ())
        targets = {
            leaf.target
            for name, leaf in record.leaves.items()
            if leaf.target and name not in dead
        }
        assert targets <= set(pool.env.variation_names), task
        pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_variation_space_keeps_the_swm_leaves(env_id):
    pool = SnvPool(env_id, num_envs=1)
    old = _old(env_id)
    new_space, old_space = pool.variation_space, old.variation_space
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
    np.testing.assert_array_equal(obs, old_obs)
    assert set(info) >= set(old_info)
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
    old_keys = set(old.infos) - {'render_time'}
    assert set(new.infos) == old_keys
    for key in old_keys:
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


@pytest.mark.parametrize('env_id', IDS)
def test_physics_values_match_the_old_env(env_id):
    pool = SnvPool(env_id, num_envs=2)
    old = [_old(env_id) for _ in range(2)]
    options = {'variation_values': PHYSICS[env_id]}
    actions = _actions(pool.action_space, 40, seed=1)
    _assert_same(
        _pool_rollout(pool, actions, seed=2, options=options),
        _old_rollout(old, actions, 2, options),
        exact=False,
    )
    values = pool.variation_values()
    for name, value in PHYSICS[env_id].items():
        np.testing.assert_allclose(values[name][:, 0], value[0])
        state = pool.state[f'physics.{name}']
        np.testing.assert_allclose(state.numpy().reshape(2), value[0])
    pool.close()
    for env in old:
        env.close()


TASKS = [
    (env_id, task)
    for env_id in IDS
    for task in RECORDS[env_id].tasks
    if task != 'qpos_match'
]


@pytest.mark.parametrize(('env_id', 'task'), TASKS)
def test_tasks_match_the_old_env(env_id, task):
    pool = SnvPool(env_id, num_envs=1, task=task)
    old = [_old(env_id, task=task)]
    assert pool.single_observation_space == old[0].observation_space
    actions = _actions(pool.action_space, 25, seed=3)
    _assert_same(
        _pool_rollout(pool, actions, seed=4),
        _old_rollout(old, actions, 4),
    )
    pool.close()
    old[0].close()


@pytest.mark.parametrize('env_id', SHORT + ['swm/QuadrupedDMControl-v0'])
def test_state_option_matches_the_old_env(env_id):
    old = _old(env_id)
    old.reset(seed=0)
    for _ in range(10):
        old.step(old.action_space.sample())
    state = np.concatenate([old.info['qpos'], old.info['qvel']])
    options = {'state': state}
    pool = SnvPool(env_id, num_envs=2)
    actions = _actions(pool.action_space, 15, seed=5)
    new = _pool_rollout(pool, actions, seed=6, options=options)
    ref = _old_rollout([old, _old(env_id)], actions, 6, options)
    if env_id == 'swm/QuadrupedDMControl-v0':
        # The old wrapper read the reset observation after a forward pass
        # with the actuators on; dm_control's reset and stable-envs turn
        # them off, which changes the IMU and force-torque sensors.
        accel = slice(78 - 30, 78)
        new[0]['observation'] = new[0]['observation'][:, : accel.start]
        ref[0]['observation'] = ref[0]['observation'][:, : accel.start]
    _assert_same(new, ref)
    with pytest.raises(ValueError, match='state option'):
        pool.reset(options={'state': state[:-1]})
    pool.close()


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
    pool.close()


@pytest.mark.parametrize('env_id', SHORT)
def test_sampled_variation(env_id):
    world = swm.World(env_id, num_envs=4, image_shape=(16, 16))
    world.reset(seed=0, options={'variation': ['all']})
    space = world.envs.variation_space
    values = world.envs.variation_values()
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
        world.envs.state['material.self'].numpy(),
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


def test_light_intensity_scales_the_model_light():
    pool = SnvPool('swm/FingerDMControl-v0', num_envs=2)
    pool.reset(options={'variation_values': {'light.intensity': [0.3]}})
    scale = pool.state['light.diffuse_scale'].numpy()
    np.testing.assert_allclose(scale, 0.5, rtol=1e-6)
    pool.close()


def test_dead_leaves_change_nothing():
    pool = SnvPool('swm/AcrobotDMControl-v0', num_envs=1, image_shape=(64, 64))
    _, infos = pool.reset(seed=0)
    frame = infos['pixels'].copy()
    dead = {
        'agent.upper_arm_density': [1400.0],
        'agent.upper_arm_locked': 0,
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
    SnvPool('swm/CheetahDMControl-v0', num_envs=1, seed=None).close()
    with pytest.raises(ValueError, match='task'):
        SnvPool('swm/CheetahDMControl-v0', num_envs=1, task='swim')
    with pytest.raises(NotImplementedError, match='rgb_array'):
        SnvPool('swm/CheetahDMControl-v0', num_envs=1, render_mode='human')


@pytest.mark.parametrize('env_id', SHORT)
def test_partial_reset_starts_the_seeded_episode(env_id):
    options = {'variation': ['all']}
    pool = SnvPool(env_id, num_envs=3)
    _, infos = pool.reset(seed=10, options=options)
    before = {k: np.copy(v) for k, v in infos.items() if k != 'env_name'}
    _, infos = pool.reset(
        seed=[None, 21, None], options=options, mask=np.array([0, 1, 0])
    )
    after = {k: np.copy(v) for k, v in infos.items() if k != 'env_name'}
    fresh = SnvPool(env_id, num_envs=3)
    _, infos = fresh.reset(seed=20, options=options)
    for key in after:
        if key == 'id':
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
