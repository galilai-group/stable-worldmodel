"""Fetch ids on stable-envs against the SWM wrapper they replace.

The old wrapper (``legacy/fetch.py``) steps Gymnasium-Robotics, so it is the
reference for observations, rewards, flags, info columns, variation values,
``compute_reward`` and frames. The same-state tests write the new State into
the old env before each step; the rollout tests compare each env with one
old env made with its seed and no render mode (in the old ``World``, the
render of each step changed the next PickAndPlace step of
Gymnasium-Robotics).
"""

import importlib
import warnings

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.envs.snv import RECORDS
from stable_worldmodel.envs.snv import fetch as snv_fetch
from stable_worldmodel.envs.snv.fetch import DEFAULT_VARIATIONS
from stable_worldmodel.policy import RandomPolicy
from stable_worldmodel.world import EnvPool, SnvPool

pytest.importorskip('gymnasium_robotics')

import mujoco  # noqa: E402
from PIL import Image  # noqa: E402

from ._snv import FakeDataset, actions, lockstep, mse  # noqa: E402
from .legacy import fetch as legacy  # noqa: E402

TASKS = ('Reach', 'Push', 'Slide', 'PickAndPlace')
IDS = [f'swm/Fetch{t}{k}-v3' for t in TASKS for k in ('', 'Dense', 'Dict')]
FLAT = [f'swm/Fetch{t}-v3' for t in TASKS]
OBJECT_IDS = [i for i in IDS if 'Reach' not in i]
EXACT = {'rtol': 0, 'atol': 0}
STEPS = 200
COLORS = {
    'table.color': np.array([0.5, 0.1, 0.9]),
    'object.color': np.array([0.2, 0.7, 0.3]),
    'background.color': np.array([0.3, 0.3, 0.6]),
    'light.intensity': np.array([0.5]),
}
# Raw MSE (uint8 scale) of the frames of the same states against the old
# MuJoCo OpenGL frames. Measured at most 8.32 (PickAndPlace, image_shape 224).
FRAME_MSE = 25.0


def _same(a, b, tolerance=None, err_msg=''):
    if tolerance:
        np.testing.assert_allclose(a, b, err_msg=err_msg, **tolerance)
    else:
        np.testing.assert_array_equal(a, b, err_msg=err_msg)


def _task(env_id):
    return next(t for t in TASKS if f'Fetch{t}' in env_id)


def _old_kwargs(env_id):
    name = env_id.removeprefix('swm/').removesuffix('-v3')
    flatten = not name.endswith('Dict')
    gym_id = name.removesuffix('Dict') + '-v4'
    return {'env_id': gym_id, 'flatten': flatten}


def _old_id(env_id):
    old = env_id.replace('swm/', 'swm-test/Old')
    if old not in gym.registry:
        gym.register(
            id=old,
            entry_point=legacy.FetchWrapper,
            kwargs=_old_kwargs(env_id),
        )
    return old


def _pair(env_id, num_envs=2, **kwargs):
    new = swm.World(env_id, num_envs=num_envs, image_shape=(32, 32), **kwargs)
    old = swm.World(
        _old_id(env_id), num_envs=num_envs, image_shape=(32, 32), **kwargs
    )
    assert isinstance(new.envs, SnvPool) and isinstance(old.envs, EnvPool)
    return new, old


def _keys(env_id):
    if env_id.endswith('Dict-v3'):
        return ('observation', 'achieved_goal', 'desired_goal', 'state')
    return ('observation', 'state', 'proprio', 'goal_state')


def _rollout(pool, actions, keys, **reset):
    _, infos = pool.reset(**reset)
    out = [{k: np.copy(infos[k]) for k in keys}]
    for action in actions:
        _, reward, terminated, truncated, infos = pool.step(action)
        out.append(
            {
                **{k: np.copy(infos[k]) for k in keys},
                'reward': reward.copy(),
                'terminated': terminated.copy(),
                'truncated': truncated.copy(),
            }
        )
    return out


def _old_rollout(env_id, num_envs, actions, keys, seed, **kwargs):
    """``_rollout`` of one old env per row, made with seed ``seed + i``."""
    envs = [
        legacy.FetchWrapper(**_old_kwargs(env_id), **kwargs)
        for _ in range(num_envs)
    ]

    def columns(obs, info):
        if isinstance(obs, dict):
            values = {**obs, **info}
        else:
            values = {'observation': obs, **info}
        return {k: values[k] for k in keys}

    def stack(rows):
        return {k: np.stack([r[k] for r in rows])[:, None] for k in keys}

    out = [
        stack([columns(*e.reset(seed=seed + i)) for i, e in enumerate(envs)])
    ]
    for action in actions:
        steps = [e.step(a) for e, a in zip(envs, action)]
        out.append(
            {
                **stack([columns(s[0], s[4]) for s in steps]),
                'reward': np.array([s[1] for s in steps], np.float32),
                'terminated': np.array([s[2] for s in steps]),
                'truncated': np.array([s[3] for s in steps]),
            }
        )
    for env in envs:
        env.close()
    return out


def _assert_same_rollout(new, old, **tolerance):
    assert len(new) == len(old)
    for t, (a, b) in enumerate(zip(new, old)):
        for key in b:
            _same(a[key], b[key], tolerance, f'{key} {t}')


def _write(old, pool, i):
    """Put the Gymnasium-Robotics env of ``old`` in the State of env ``i``."""
    u = old.unwrapped
    s = pool.state[i]
    u.data.qpos[:] = s.qpos
    u.data.qvel[:] = s.qvel
    u.data.time = float(s.time[0])
    u.goal = np.array(s.goal)
    u.initial_gripper_xpos[:] = s.initial_gripper_xpos
    mujoco.mj_forward(u.model, u.data)
    u.data.qacc_warmstart[:] = s.warmstart
    # The next action moves the mocap from the gripper pose of the last
    # kinematics, which PickAndPlace does not refresh after a step; the
    # State keeps that pose.
    body = mujoco.mj_name2id(
        u.model, mujoco.mjtObj.mjOBJ_BODY, 'robot0:gripper_link'
    )
    u.data.xpos[body] = s['controller.position']
    u.data.xquat[body] = s['controller.quaternion']


def _scripted(task, proprio, goal):
    """Actions that reach the goal (Reach) or push the object (others)."""
    grip = proprio[:, :3]
    gripper = np.zeros((len(grip), 1))
    if task == 'Reach':
        target = goal
    else:
        obj = proprio[:, 3:6]
        way = goal[:, :2] - obj[:, :2]
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6)
        behind = obj[:, :2] - 0.06 * way
        near = np.linalg.norm(grip[:, :2] - behind, axis=1) < 0.02
        low = grip[:, 2] < obj[:, 2] + 0.01
        hover = np.c_[behind, obj[:, 2] + 0.06]
        down = np.c_[behind, obj[:, 2]]
        push = np.c_[grip[:, :2] + 0.05 * way, obj[:, 2]]
        target = np.where(
            near[:, None], np.where(low[:, None], push, down), hover
        )
        if task == 'PickAndPlace':
            gripper[:] = 1.0
    move = np.clip(10 * (target - grip), -1, 1)
    return np.c_[move, gripper].astype(np.float32)


def test_records():
    assert set(IDS) <= set(RECORDS)
    for env_id in IDS:
        assert gym.spec(env_id).entry_point.endswith('snv:SnvEnv')


@pytest.mark.parametrize('env_id', IDS)
def test_same_state_rollout_matches_the_old_env(env_id):
    """Each step starts the old env at the new State; four episodes."""
    task = _task(env_id)
    n = 3
    pool = SnvPool(env_id, num_envs=n)
    olds = [legacy.FetchWrapper(**_old_kwargs(env_id)) for _ in range(n)]
    for i, old in enumerate(olds):
        old.reset(seed=i)
    successes = moved = 0
    unwrapped = [old.unwrapped for old in olds]

    def act(infos):
        return _scripted(
            task, infos['proprio'][:, 0], infos['goal_state'][:, 0]
        )

    for episode in range(STEPS // 50):
        _, infos = pool.reset(seed=10 * episode)
        start = infos['proprio'][:, 0, 3:6].copy()
        for t, _, out, old_outs in lockstep(
            pool, unwrapped, _write, act, infos, 50
        ):
            _, _, terminated, truncated, infos = out
            success = pool.state['is_success'].cpu().numpy()
            for i, (obs, old_reward, old_terminated, _, info) in enumerate(
                old_outs
            ):
                np.testing.assert_allclose(
                    infos['proprio'][i, 0], obs['observation'], **EXACT
                )
                np.testing.assert_array_equal(
                    infos['goal_state'][i, 0], obs['desired_goal']
                )
                np.testing.assert_allclose(
                    infos['reward'][i, 0], old_reward, **EXACT
                )
                assert bool(terminated[i]) == bool(old_terminated)
                assert success[i] == info['is_success']
                successes += bool(info['is_success'])
            assert truncated.all() == (t == 49)
        if task != 'Reach':
            shift = np.linalg.norm(
                infos['proprio'][:, 0, 3:6] - start, axis=1
            ).max()
            moved += bool(shift > 0.02)
    if task == 'Reach':
        assert successes > 0
    else:
        assert moved > 0
    for old in olds:
        old.close()
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_gym_make_matches_the_old_env(env_id):
    env = gym.make(env_id)
    old = gym.make(_old_id(env_id))
    assert env.observation_space == old.observation_space
    assert env.action_space == old.action_space
    obs, info = env.reset(seed=3)
    old_obs, old_info = old.reset(seed=3)
    np.testing.assert_equal(obs, old_obs)
    assert set(info) == set(old_info)
    for action in actions(env, 60, seed=1):
        obs, reward, terminated, truncated, info = env.step(action)
        old_obs, old_reward, old_terminated, old_truncated, old_info = (
            old.step(action)
        )
        if isinstance(obs, dict):
            for key, value in old_obs.items():
                _same(obs[key], value, err_msg=key)
        else:
            _same(obs, old_obs)
        assert reward == old_reward
        assert (terminated, truncated) == (old_terminated, old_truncated)
        assert set(info) == set(old_info)
        for key, value in old_info.items():
            assert type(info[key]) is type(value), key
            if isinstance(value, np.ndarray):
                _same(info[key], value, err_msg=key)
            else:
                assert info[key] == value, key
        if terminated or truncated:
            break
    assert truncated
    assert env.render().shape == (224, 224, 3)
    env.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_info_columns_match_the_old_env(env_id):
    new, old = _pair(env_id)
    for world in (new, old):
        world.set_policy(RandomPolicy(seed=0))
        world.envs.reset(seed=0)
        world.infos = world.envs.step(world.policy.get_action(None))[-1]
    assert set(new.infos) == set(old.infos)
    for key in old.infos:
        if key == 'env_name':
            assert new.infos[key] == old.infos[key]
            continue
        assert np.shape(new.infos[key]) == np.shape(old.infos[key]), key
        assert new.infos[key].dtype == old.infos[key].dtype, key
    new.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_rollouts_match_the_old_env(env_id):
    world = swm.World(env_id, num_envs=3, image_shape=(32, 32))
    acts = actions(world.envs, 50)
    keys = _keys(env_id)
    new = _rollout(world.envs, acts, keys, seed=5)
    _assert_same_rollout(new, _old_rollout(env_id, 3, acts, keys, 5))
    assert new[-1]['truncated'].all()
    world.close()


START_VALUES = {
    'agent.start_position': np.array([1.3, 0.8]),
    'goal.start_position': np.array([1.2, 0.7, 0.4247]),
}
BLOCK_VALUES = {
    **START_VALUES,
    'block.start_position': np.array([1.4, 0.65]),
    'block.angle': np.array([0.5]),
}
LOOK_VALUES = {
    'light.intensity': np.array([0.25]),
    'background.color': np.array([0.5, 0.1, 0.9]),
    'table.color': np.array([0.5, 0.1, 0.9]),
    'object.color': np.array([0.5, 0.1, 0.9]),
    'camera.angle_delta': np.array([[3.0, -2.0]]),
    'rendering.transparent_arm': 1,
}


@pytest.mark.parametrize(
    ('env_id', 'values'),
    [
        ('swm/FetchReach-v3', START_VALUES),
        *((env_id, BLOCK_VALUES) for env_id in OBJECT_IDS[:3]),
        ('swm/FetchPush-v3', LOOK_VALUES),
    ],
)
def test_set_values_read_back(env_id, values):
    """Set values give the old rollouts and read back from the pool and
    from the ``gym.make`` variation space."""
    new, old = _pair(env_id)
    options = {'variation_values': values}
    acts = actions(new.envs, 30, seed=2)
    keys = _keys(env_id)
    _assert_same_rollout(
        _rollout(new.envs, acts, keys, seed=1, options=options),
        _rollout(old.envs, acts, keys, seed=1, options=options),
    )
    read = new.envs.variation_values()
    new.close()
    old.close()
    env = gym.make(env_id)
    env.reset(options=options)
    space = env.get_wrapper_attr('variation_space')
    for name, value in values.items():
        np.testing.assert_allclose(
            read[name], [value] * 2, rtol=1e-6, err_msg=name
        )
        leaf = swm.utils.get_in(space, name.split('.'))
        np.testing.assert_allclose(leaf.value, value, rtol=1e-6, err_msg=name)
    if 'light.intensity' in values:
        assert read['light.intensity'].dtype == np.float64
    env.close()


def test_init_value_mass_matches_the_old_env():
    env_id = 'swm/FetchPushDense-v3'
    mass = {'block.mass': np.array([7.5])}
    new, old = _pair(env_id, init_value=mass)
    acts = actions(new.envs, 50, seed=3)
    keys = _keys(env_id)
    _assert_same_rollout(
        _rollout(new.envs, acts, keys, seed=4),
        _rollout(old.envs, acts, keys, seed=4),
        rtol=1e-9,
        atol=1e-9,
    )
    np.testing.assert_allclose(new.envs.variation_values()['block.mass'], 7.5)
    new.envs.reset(seed=8)
    np.testing.assert_allclose(new.envs.variation_values()['block.mass'], 7.5)
    new.close()
    old.close()


def test_init_value_applies_at_each_reset():
    color = np.array([0.6, 0.2, 0.1])
    start = np.array([1.3, 0.8])
    pool = SnvPool(
        'swm/FetchPush-v3',
        num_envs=2,
        init_value={'table.color': color, 'agent.start_position': start},
    )
    default = SnvPool('swm/FetchPush-v3', num_envs=2)
    space = pool.variation_space
    np.testing.assert_allclose(space['table']['color'].init_value, color)
    for seed in (0, 1):
        pool.reset(seed=seed, options={'variation': []})
        default.reset(seed=seed, options={'variation': []})
        values = pool.variation_values()
        np.testing.assert_allclose(
            values['table.color'], [color] * 2, rtol=1e-6
        )
        np.testing.assert_allclose(values['agent.start_position'], [start] * 2)
        np.testing.assert_allclose(
            pool.state.initial_gripper_xpos[:, :2].numpy(), [start] * 2
        )
        assert not np.array_equal(
            pool.env.render().numpy(), default.env.render().numpy()
        )
    pool.reset(seed=0, options={'variation': ['table.color']})
    assert not np.allclose(pool.variation_values()['table.color'], color)
    pool.close()
    default.close()


def test_mass_per_reset_value():
    pool = SnvPool('swm/FetchPushDense-v3', num_envs=2)
    pool.reset(seed=0, options={'variation_values': {'block.mass': [1.25]}})
    np.testing.assert_allclose(pool.variation_values()['block.mass'], 1.25)
    pool.reset(seed=0, options={'variation': []})
    np.testing.assert_allclose(
        pool.variation_values()['block.mass'], snv_fetch.OBJECT_MASS
    )
    pool.close()


@pytest.mark.parametrize('env_id', ['swm/FetchReach-v3', 'swm/FetchPush-v3'])
def test_variation_space_keeps_the_swm_leaves(env_id):
    pool = SnvPool(env_id, num_envs=1)
    old = legacy.FetchWrapper(**_old_kwargs(env_id))
    new_space, old_space = pool.variation_space, old.variation_space
    assert isinstance(new_space, swm.spaces.Dict)
    assert sorted(new_space.names()) == sorted(old_space.names())
    for name in old_space.names():
        a = swm.utils.get_in(new_space, name.split('.'))
        b = swm.utils.get_in(old_space, name.split('.'))
        assert type(a) is type(b), name
        if hasattr(b, 'low'):
            np.testing.assert_array_equal(a.low, b.low, err_msg=name)
            np.testing.assert_array_equal(a.high, b.high, err_msg=name)
            assert a.dtype == b.dtype, name
            assert a.shape == b.shape, name
        np.testing.assert_array_equal(a.init_value, b.init_value, name)
    pool.close()
    old.close()


def test_model_constants_are_the_source_values():
    old = legacy.FetchWrapper(env_id='FetchPush-v4')
    model = old.unwrapped.model
    light = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, 'light0')
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'object0')
    np.testing.assert_allclose(
        model.light_diffuse[light], [snv_fetch.LIGHT0] * 3, rtol=1e-7
    )
    assert model.body_mass[body] == snv_fetch.OBJECT_MASS
    old.close()


@pytest.mark.parametrize('env_id', ['swm/FetchReach-v3', 'swm/FetchPush-v3'])
@pytest.mark.parametrize('names', [['all'], ['block'], ['object.color']])
def test_sampled_variation(env_id, names):
    if env_id == 'swm/FetchReach-v3' and names == ['block']:
        names = ['agent']
    world = swm.World(env_id, num_envs=4, image_shape=(16, 16))
    world.set_policy(RandomPolicy(seed=0))
    world.reset(seed=0, options={'variation': names})
    space = world.envs.variation_space
    values = world.envs.variation_values()
    leaves = [
        n
        for n in space.names()
        if names == ['all'] or n in names or n.split('.')[0] in names
    ]
    assert leaves
    for name in leaves:
        leaf = swm.utils.get_in(space, name.split('.'))
        value = values[name]
        np.testing.assert_array_equal(
            world.infos[f'variation.{name}'][:, 0], value
        )
        if hasattr(leaf, 'low'):
            assert (value >= leaf.low - 1e-6).all(), name
            assert (value <= leaf.high + 1e-6).all(), name
            if np.any(leaf.low != leaf.high):
                assert len(np.unique(value, axis=0)) > 1, name
    world.close()


@pytest.mark.parametrize('env_id', ['swm/FetchReach-v3', 'swm/FetchPush-v3'])
def test_start_columns_hold_for_the_episode(env_id):
    pool = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    _, infos = pool.reset(seed=2, options={'variation': ['all']})
    keys = [k for k in infos if k.startswith('variation.')]
    assert 'variation.agent.start_position' in keys
    assert 'variation.goal.start_position' in keys
    first = {k: np.copy(infos[k]) for k in keys}
    for action in actions(pool, 10):
        _, _, _, _, infos = pool.step(action)
    for key in keys:
        np.testing.assert_array_equal(infos[key], first[key], key)
    np.testing.assert_array_equal(
        infos['variation.agent.start_position'][:, 0],
        pool.state.initial_gripper_xpos[:, :2].numpy(),
    )
    np.testing.assert_array_equal(
        infos['variation.goal.start_position'][:, 0], pool.state.goal.numpy()
    )
    if env_id == 'swm/FetchPush-v3':
        np.testing.assert_array_equal(
            infos['variation.block.start_position'][:, 0],
            pool.state.initial_object_position[:, :2].numpy(),
        )
    pool.close()


def test_default_resets_sample_the_default_leaves():
    pool = SnvPool('swm/FetchPush-v3', num_envs=4)
    pool.reset(seed=0)
    values = pool.variation_values()
    for name in DEFAULT_VARIATIONS:
        assert len(np.unique(values[name], axis=0)) > 1, name
    assert 'variation.table.color' not in pool._infos
    pool.reset(seed=0, options={'variation': []})
    values = pool.variation_values()
    assert len(np.unique(values['table.color'], axis=0)) == 1
    pool.close()


def test_reach_keeps_the_object_color():
    pool = SnvPool('swm/FetchReach-v3', num_envs=3)
    pool.reset(seed=0, options={'variation': ['object.color']})
    first = pool.variation_values()['object.color'].copy()
    assert len(np.unique(first, axis=0)) == 3
    pool.reset(seed=0, options={'variation': ['object.color']})
    np.testing.assert_array_equal(
        pool.variation_values()['object.color'], first
    )
    pool.reset(
        seed=0, options={'variation_values': {'object.color': [0.1, 0.2, 0.3]}}
    )
    np.testing.assert_allclose(
        pool.variation_values()['object.color'], [[0.1, 0.2, 0.3]] * 3
    )
    pool.close()


def test_unknown_variation_leaf_raises():
    pool = SnvPool('swm/FetchReach-v3', num_envs=1)
    with pytest.raises(ValueError, match='block.mass'):
        pool.reset(seed=0, options={'variation': ['block.mass']})
    pool.close()


@pytest.mark.parametrize(
    ('env_id', 'kwargs', 'like'),
    [
        ('swm/FetchPush-v3', {'flatten': False}, 'swm/FetchPushDict-v3'),
        ('swm/FetchPushDict-v3', {'flatten': True}, 'swm/FetchPush-v3'),
        (
            'swm/FetchPush-v3',
            {'env_id': 'FetchPushDense-v4'},
            'swm/FetchPushDense-v3',
        ),
        ('swm/FetchReach-v3', {'env_id': 'FetchPush-v4'}, 'swm/FetchPush-v3'),
    ],
)
def test_env_id_and_flatten_arguments(env_id, kwargs, like):
    pool = SnvPool(env_id, num_envs=2, **kwargs)
    reference = SnvPool(like, num_envs=2)
    assert pool.record.observation == reference.record.observation
    assert pool.cls == reference.cls
    assert pool.variation_space.names() == reference.variation_space.names()
    acts = actions(pool, 10)
    keys = _keys(like)
    _assert_same_rollout(
        _rollout(pool, acts, keys, seed=0),
        _rollout(reference, acts, keys, seed=0),
    )
    pool.close()
    reference.close()
    with pytest.raises(ValueError, match='env_id'):
        SnvPool(env_id, num_envs=1, env_id='FetchReach-v1')


def test_dense_dict_combination():
    pool = SnvPool(
        'swm/FetchReachDict-v3', num_envs=1, env_id='FetchReachDense-v4'
    )
    assert pool.cls == 'FetchReachDense'
    assert pool.record.observation[0] == 'observation'
    assert len(pool.record.observation) == 3
    pool.close()


def test_reach_has_no_block_leaves():
    env = gym.make('swm/FetchReachDense-v3')
    env.reset(seed=0)
    assert 'block' not in env.get_wrapper_attr('variation_space').spaces
    env.close()


def test_render_has_the_resolution():
    env = gym.make('swm/FetchReach-v3')
    obs, _ = env.reset(seed=0)
    assert obs.shape == (13,)
    assert env.render().shape == (224, 224, 3)
    env.close()
    env = gym.make('swm/FetchReach-v3', resolution=96)
    env.reset(seed=0)
    assert env.render().shape == (96, 96, 3)
    env.close()


def test_frames_are_drawn_at_480_and_resized():
    pool = SnvPool('swm/FetchPush-v3', num_envs=2, image_shape=(48, 32))
    _, infos = pool.reset(seed=0)
    assert pool.env.frame_spec.shape == (480, 480, 3)
    assert infos['pixels'].shape == (2, 1, 48, 32, 3)
    _, _, _, _, infos = pool.step(np.zeros((2, 4), np.float32))
    assert infos['pixels'].shape == (2, 1, 48, 32, 3)
    pool.close()


@pytest.mark.parametrize('colors', ['default', 'set'])
@pytest.mark.parametrize('env_id', FLAT)
def test_frames_against_the_old_renderer(env_id, colors):
    """Raw MSE of the frames of one old env per seed, at 480, 224 and 64.

    The render of each old PickAndPlace step changes its next step, so
    those states drift apart.
    """
    n = 2
    options = {'variation': []}
    if colors == 'set':
        options['variation_values'] = dict(COLORS)
    pools = {
        size: SnvPool(env_id, num_envs=n, image_shape=(size, size))
        for size in (224, 64)
    }
    olds = [
        legacy.FetchWrapper(**_old_kwargs(env_id), render_mode='rgb_array')
        for _ in range(n)
    ]
    for i, old in enumerate(olds):
        old.reset(seed=3 + i, options=options)
    errors = {480: [], 224: [], 64: []}
    acts = actions(pools[224], 8, seed=4)
    infos = {
        size: pool.reset(seed=3, options=options)[1]
        for size, pool in pools.items()
    }
    for k in range(len(acts) + 1):
        native = pools[224].env.render().numpy()
        for i, old in enumerate(olds):
            u = old.unwrapped
            small = old.render()
            errors[480].append(mse(native[i], u.render()))
            errors[224].append(mse(infos[224]['pixels'][i, 0], small))
            pil = Image.fromarray(small).resize((64, 64), Image.BILINEAR)
            errors[64].append(mse(infos[64]['pixels'][i, 0], pil))
        if k < len(acts):
            for i, old in enumerate(olds):
                old.step(acts[k][i])
            infos = {
                size: pool.step(acts[k])[-1] for size, pool in pools.items()
            }
    means = {size: float(np.mean(v)) for size, v in errors.items()}
    assert max(means.values()) < FRAME_MSE
    if 'PickAndPlace' not in env_id:
        # Measured at most 0.06.
        assert means[480] < 1.0
    for old in olds:
        old.close()
    for pool in pools.values():
        pool.close()


@pytest.mark.parametrize(
    'env_id',
    [
        'swm/FetchPushDict-v3',
        'swm/FetchReachDense-v3',
        'swm/FetchPickAndPlace-v3',
    ],
)
def test_compute_reward_matches_the_old_env(env_id):
    """HER calls ``env.unwrapped.compute_reward(achieved, desired, info)``."""
    env = gym.make(env_id)
    old = gym.make(_old_id(env_id))
    env.reset(seed=0)
    old.reset(seed=0)
    rng = np.random.default_rng(0)
    achieved = rng.uniform(1.0, 1.5, (2, 5, 3))
    desired = achieved + rng.normal(0, 0.05, (2, 5, 3))
    for a, d in ((achieved, desired), (achieved[0, 0], desired[0, 0])):
        got = env.unwrapped.compute_reward(a, d, {})
        want = old.unwrapped.compute_reward(a, d, {})
        assert type(got) is type(want)
        assert np.asarray(got).dtype == np.asarray(want).dtype
        np.testing.assert_array_equal(got, want)
    got = env.get_wrapper_attr('compute_reward')(achieved, desired, None)
    np.testing.assert_array_equal(
        got, old.unwrapped.compute_reward(achieved, desired, None)
    )
    if 'Dense' not in env_id:
        assert set(np.unique(got)) == {-1.0, 0.0}
    env.close()
    old.close()


def test_router_reads_the_task_fields():
    pool = SnvPool('swm/FetchPush-v3', num_envs=2)
    _, infos = pool.reset(seed=0)
    s = pool.state
    np.testing.assert_array_equal(s.goal.numpy(), infos['goal_state'][:, 0])
    np.testing.assert_array_equal(s.proprio.numpy(), infos['proprio'][:, 0])
    assert tuple(s.initial_gripper_xpos.shape) == (2, 3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        env = pool.envs[1].unwrapped
    np.testing.assert_array_equal(env.goal, s.goal[1].numpy())
    np.testing.assert_array_equal(
        env.variation_space['agent']['start_position'].value,
        s.initial_gripper_xpos[1, :2].numpy(),
    )
    pool.close()


def _dataset(env_id, episodes, steps):
    """Episodes of the old env, with the columns of a Fetch dataset."""
    rows = []
    for e in range(episodes):
        env = legacy.FetchWrapper(**_old_kwargs(env_id))
        infos = [env.reset(seed=100 + e)[1]]
        for action in actions(env, steps - 1, seed=e):
            infos.append(env.step(action)[-1])
        env.close()
        rows.append(
            [{'proprio': i['proprio'], 'state': i['state']} for i in infos]
        )
    return FakeDataset(lambda e, t: rows[e][t], action_shape=(4,))


def _old_start(env_id, options):
    """The source observation after a reset with the object pose and goal
    of ``options``, set as the SWM wrapper set its physical variations."""
    old = legacy.FetchWrapper(**_old_kwargs(env_id))
    old.reset(seed=0, options={'variation': []})
    u = old.unwrapped
    if 'object_qpos' in options:
        u.data.qpos[-7:] = options['object_qpos']
    u.goal = np.asarray(options['goal_state'], np.float64).copy()
    mujoco.mj_forward(u.model, u.data)
    obs = u._get_obs()
    old.close()
    return obs


@pytest.mark.parametrize(
    'env_id',
    [
        'swm/FetchReach-v3',
        'swm/FetchPush-v3',
        'swm/FetchPickAndPlaceDict-v3',
    ],
)
def test_dataset_evaluation_with_several_envs(env_id):
    n = 3
    dataset = _dataset(env_id, episodes=3, steps=8)
    world = swm.World(
        env_id, num_envs=n, image_shape=(16, 16), max_episode_steps=4
    )
    world.set_policy(RandomPolicy(seed=0))
    seen = {}
    reset = world.reset

    def spy(seed=None, options=None):
        reset(seed=seed, options=options)
        seen['options'] = options
        seen['proprio'] = world.infos['proprio'][:, 0].copy()
        seen['goal'] = world.infos['goal_state'][:, 0].copy()
        seen['variation'] = {
            k: v.copy() for k, v in world.envs.variation_values().items()
        }

    world.reset = spy
    episodes, starts, offset = [2, 0, 1], [0, 3, 1], 4
    results = world.evaluate(
        dataset=dataset,
        episodes_idx=episodes,
        start_steps=starts,
        goal_offset=offset,
        eval_budget=2,
    )
    assert results['episode_successes'].shape == (n,)
    task = _task(env_id)
    for i, (e, t) in enumerate(zip(episodes, starts)):
        start = dataset.row(e, t)['proprio']
        end = dataset.row(e, t + offset)['proprio']
        goal = end[0:3] if task == 'Reach' else end[3:6]
        np.testing.assert_array_equal(seen['goal'][i], goal)
        np.testing.assert_array_equal(
            seen['variation']['goal.start_position'][i], goal
        )
        if task != 'Reach':
            np.testing.assert_allclose(seen['proprio'][i, 3:6], start[3:6])
            np.testing.assert_allclose(
                seen['proprio'][i, 11:14], start[11:14], atol=1e-9
            )
            np.testing.assert_allclose(
                seen['variation']['block.start_position'][i], start[3:5]
            )
        obs = _old_start(env_id, seen['options'][i])
        np.testing.assert_allclose(
            seen['proprio'][i], obs['observation'], rtol=0, atol=1e-12
        )
    world.close()


def test_object_qpos_needs_an_object():
    pool = SnvPool('swm/FetchReach-v3', num_envs=1)
    with pytest.raises(ValueError, match='object'):
        pool.reset(seed=0, options={'object_qpos': np.zeros(7)})
    pool.close()


def test_unsupported_arguments_raise():
    with pytest.raises(NotImplementedError, match='rgb_array'):
        SnvPool('swm/FetchReach-v3', num_envs=1, render_mode='human')


def test_old_import_paths():
    import stable_worldmodel.envs.gymnasium_robotics as package
    from stable_worldmodel.envs.snv import SnvEnv

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        from stable_worldmodel.envs.gymnasium_robotics import fetch
    with pytest.warns(DeprecationWarning, match='deprecated'):
        importlib.reload(fetch)
    assert package.DEFAULT_VARIATIONS == DEFAULT_VARIATIONS
    with pytest.warns(DeprecationWarning, match='FetchWrapper'):
        env = package.FetchWrapper('FetchPushDense-v4', flatten=False)
    assert isinstance(env, SnvEnv)
    assert env._pool.cls == 'FetchPushDense'
    assert isinstance(env.observation_space, gym.spaces.Dict)
    env.close()
    with pytest.warns(DeprecationWarning, match='FetchWrapper'):
        env = package.FetchWrapper('FetchPush-v4', {'block.mass': [3.0]}, 64)
    env.reset(seed=0)
    np.testing.assert_allclose(
        env._pool.variation_values()['block.mass'], [[3.0]]
    )
    assert env.render().shape == (64, 64, 3)
    env.close()
