"""swm/SimplePointMaze-v0 and swm/Piecewise-v0 on stable-envs, compared
with the SWM envs that they replace."""

import warnings

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.policy import PiecewiseExpert, RandomPolicy
from stable_worldmodel.utils import get_in
from stable_worldmodel.world import EnvPool, SnvPool

from .legacy.piecewise_env import PiecewiseEnv
from .legacy.simple_point_maze_env import SimplePointMazeEnv

MAZE = 'swm/SimplePointMaze-v0'
PIECEWISE = 'swm/Piecewise-v0'
IDS = [MAZE, PIECEWISE]
OLD = {MAZE: SimplePointMazeEnv, PIECEWISE: PiecewiseEnv}
NATIVE = {MAZE: 500, PIECEWISE: 224}
# Pixel MSE bound against the SWM renderer: Piecewise draws the same
# pixels; SimplePointMaze draws without Matplotlib.
FRAME_MSE = {MAZE: 4.0, PIECEWISE: 0.01}


def _old_id(env_id):
    """A Gymnasium id of the SWM implementation of ``env_id``."""
    old = env_id.replace('swm/', 'swm-test/Old')
    if old not in gym.registry:
        gym.register(id=old, entry_point=OLD[env_id])
    return old


def _old_envs(env_id, n, seed, options=None, **kwargs):
    """``n`` SWM envs; env ``i`` is reset with ``seed + i``."""
    envs = [OLD[env_id](render_mode='rgb_array', **kwargs) for _ in range(n)]
    infos = [
        env.reset(seed=seed + i, options=options)[1]
        for i, env in enumerate(envs)
    ]
    return envs, infos


def _actions(env_id, n, steps, seed=0):
    high = 0.3 if env_id == MAZE else 1.2
    rng = np.random.default_rng(seed)
    return rng.uniform(-high, high, (steps, n, 2)).astype(np.float32)


def _columns(infos, keys):
    return {k: np.asarray(infos[k]) for k in keys}


def _mse(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.mean((a - b) ** 2))


@pytest.mark.parametrize('env_id', IDS)
def test_world_uses_one_batched_env(env_id):
    world = swm.World(env_id, num_envs=3, image_shape=(32, 32))
    assert isinstance(world.envs, SnvPool)
    assert world.envs.action_space.shape == (3, 2)
    world.close()


@pytest.mark.parametrize('env_id', IDS)
@pytest.mark.parametrize('options', [None, {'variation': ['all']}])
def test_info_columns_match_the_old_env(env_id, options):
    new = swm.World(env_id, num_envs=2, image_shape=(32, 32))
    old = swm.World(_old_id(env_id), num_envs=2, image_shape=(32, 32))
    assert isinstance(old.envs, EnvPool)
    for world in (new, old):
        world.set_policy(RandomPolicy(seed=0))
        world.reset(seed=0, options=options)
        world.infos = world.envs.step(world.policy.get_action(world.infos))[-1]
    old_keys = set(old.infos) - {'render_time'}
    assert set(new.infos) == old_keys
    for key in old_keys:
        if key == 'env_name':
            assert new.infos[key] == old.infos[key]
            continue
        a, b = np.asarray(new.infos[key]), np.asarray(old.infos[key])
        assert a.shape == b.shape, key
        assert a.dtype == b.dtype, (key, a.dtype, b.dtype)
    new.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_seeded_episode_matches_the_old_env(env_id):
    n, steps = 3, 15
    keys = ['observation']
    if env_id == PIECEWISE:
        keys += ['state', 'goal_state', 'distance_to_target']
    pool = SnvPool(env_id, num_envs=n)
    _, infos = pool.reset(seed=5)
    olds, old_infos = _old_envs(env_id, n, 5)
    obs = [env.reset(seed=5 + i)[0] for i, env in enumerate(olds)]
    np.testing.assert_allclose(
        infos['observation'][:, 0], np.stack(obs), rtol=0, atol=1e-5
    )
    for action in _actions(env_id, n, steps):
        _, reward, terminated, _, infos = pool.step(action)
        outs = [env.step(a) for env, a in zip(olds, action)]
        new = _columns(infos, keys)
        for key in keys:
            if key == 'observation':
                old = np.stack([np.asarray(o[0]) for o in outs])
            else:
                old = np.stack([np.asarray(o[4][key]) for o in outs])
            np.testing.assert_allclose(
                new[key][:, 0], old, rtol=0, atol=1e-4, err_msg=key
            )
        np.testing.assert_allclose(reward, [o[1] for o in outs])
        assert terminated.tolist() == [bool(o[2]) for o in outs]
    pool.close()


SAMPLED = {
    MAZE: [['all'], ['walls', 'agent', 'goal'], ['agent.color', 'walls']],
    PIECEWISE: [['all'], ['zones'], ['agent.speed', 'target.position']],
}


@pytest.mark.parametrize(
    'env_id, names', [(e, n) for e in IDS for n in SAMPLED[e]]
)
def test_sampled_variation_matches_the_old_env(env_id, names):
    n = 3
    new = swm.World(env_id, num_envs=n, image_shape=(16, 16))
    old = swm.World(_old_id(env_id), num_envs=n, image_shape=(16, 16))
    for world in (new, old):
        world.reset(seed=7, options={'variation': names})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        spaces = [e.unwrapped.variation_space for e in old.envs.envs]
    leaves = [
        k
        for k in spaces[0].names()
        if names == ['all'] or k in names or k.split('.')[0] in names
    ]
    assert leaves
    new_keys = {k for k in new.infos if k.startswith('variation.')}
    assert new_keys == {f'variation.{k}' for k in leaves}
    for leaf in leaves:
        expected = np.stack(
            [
                np.asarray(get_in(space, leaf.split('.')).value)
                for space in spaces
            ]
        )
        column = np.asarray(new.infos[f'variation.{leaf}'])[:, 0]
        assert column.shape == expected.shape, leaf
        np.testing.assert_allclose(
            column.astype(np.float64),
            expected.astype(np.float64),
            rtol=0,
            atol=1e-5,
            err_msg=leaf,
        )
    new.close()
    old.close()


FRAME_CASES = [
    (MAZE, {}, None),
    (MAZE, {}, {'variation': ['all']}),
    (MAZE, {'show_goal': False}, None),
    (PIECEWISE, {}, None),
    (PIECEWISE, {}, {'variation': ['all']}),
    (PIECEWISE, {'render_target': True, 'grid_n': 3}, None),
    (
        PIECEWISE,
        {
            'init_value': {
                'rendering.render_zones': 1,
                'rendering.render_bias_field': 1,
            }
        },
        None,
    ),
]


@pytest.mark.parametrize('env_id, kwargs, options', FRAME_CASES)
def test_frames_match_the_old_env(env_id, kwargs, options):
    n = 3
    pool = SnvPool(env_id, num_envs=n, **kwargs)
    pool.reset(seed=11, options=options)
    olds, old_infos = _old_envs(env_id, n, 11, options, **kwargs)
    errors = {}
    for t, action in enumerate([None, *_actions(env_id, n, 3)]):
        if action is not None:
            pool.step(action)
            for env, a in zip(olds, action):
                env.step(a)
        new = pool.env.render().cpu().numpy()
        old = np.stack([env.render() for env in olds])
        assert new.shape == old.shape == (n, NATIVE[env_id], NATIVE[env_id], 3)
        errors[f'pixels_{t}'] = _mse(new, old)
    if env_id == MAZE:
        goal = pool.env.render(pool.env.goal_render_state(pool._state))
        old_goal = np.stack([info['goal'] for info in old_infos])
        errors['goal'] = _mse(goal.cpu().numpy(), old_goal)
    print(f'MSE {env_id} {kwargs} {options}: {errors}')
    assert max(errors.values()) < FRAME_MSE[env_id], errors
    for env in olds:
        env.close()
    pool.close()


def test_piecewise_settings_match_the_old_env():
    n = 2
    kwargs = {
        'grid_n': 3,
        'init_value': {
            'agent.speed': np.array([3.0], np.float32),
            'agent.position': np.array([30.0, 40.0], np.float32),
        },
    }
    options = {
        'variation': ['target.position'],
        'variation_values': {
            'agent.color': np.array([1, 2, 3], np.uint8),
            'zones.bias_4': np.array([1.5, -0.5], np.float32),
        },
    }
    pool = SnvPool(PIECEWISE, num_envs=n, **kwargs)
    _, infos = pool.reset(seed=3, options=options)
    olds, _ = _old_envs(PIECEWISE, n, 3, options, **kwargs)
    assert pool.state.grid_n == 3
    np.testing.assert_allclose(infos['state'][:, 0], [[30.0, 40.0]] * n)
    values = pool.variation_values()
    for i, env in enumerate(olds):
        space = env.variation_space
        np.testing.assert_allclose(
            infos['goal_state'][i, 0], space['target']['position'].value
        )
        for leaf in ('agent.speed', 'agent.color', 'zones.bias_4'):
            group, name = leaf.split('.')
            np.testing.assert_allclose(
                values[leaf][i], space[group][name].value, err_msg=leaf
            )
    for action in _actions(PIECEWISE, n, 10):
        _, _, _, _, infos = pool.step(action)
        old = np.stack(
            [env.step(a)[4]['state'] for env, a in zip(olds, action)]
        )
        np.testing.assert_allclose(infos['state'][:, 0], old, atol=1e-4)
    pool.close()


def test_piecewise_state_options():
    pool = SnvPool(PIECEWISE, num_envs=2)
    _, infos = pool.reset(
        seed=0, options={'state': [50.0, 60.0], 'target_state': [90.0, 90.0]}
    )
    np.testing.assert_allclose(infos['state'][:, 0], [[50.0, 60.0]] * 2)
    np.testing.assert_allclose(infos['goal_state'][:, 0], [[90.0, 90.0]] * 2)
    pool.close()


def test_maze_wall_settings_match_the_old_env():
    n = 3
    kwargs = {
        'max_walls': 8,
        'min_walls': 3,
        'wall_min_size': 0.3,
        'wall_max_size': 1.0,
    }
    options = {'variation': ['all']}
    pool = SnvPool(MAZE, num_envs=n, **kwargs)
    pool.reset(seed=2, options=options)
    olds, _ = _old_envs(MAZE, n, 2, options, **kwargs)
    values = pool.variation_values()
    assert values['walls.positions'].shape == (n, 8, 2)
    for i, env in enumerate(olds):
        for leaf in ('walls.number', 'walls.shape', 'walls.positions'):
            group, name = leaf.split('.')
            np.testing.assert_allclose(
                values[leaf][i],
                env.variation_space[group][name].value,
                atol=1e-6,
                err_msg=leaf,
            )
    assert pool.state.max_walls == 8
    pool.close()


def test_maze_variation_values_and_scalar_shapes():
    pool = SnvPool(MAZE, num_envs=2)
    pool.reset(
        seed=0,
        options={
            'variation': ['agent.position'],
            'variation_values': {'agent.speed': 0.5},
        },
    )
    values = pool.variation_values()
    assert values['agent.speed'].shape == (2,)
    np.testing.assert_allclose(values['agent.speed'], 0.5, rtol=1e-6)
    assert values['agent.radius'].shape == (2,)
    with pytest.warns(DeprecationWarning):
        env = pool.envs[0].unwrapped
    assert np.shape(env.variation_space['agent']['radius'].value) == ()
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_partial_reset_starts_the_seeded_episode(env_id):
    pool = SnvPool(env_id, num_envs=3)
    _, infos = pool.reset(seed=10)
    before = infos['observation'].copy()
    _, infos = pool.reset(seed=[None, 21, None], mask=np.array([0, 1, 0]))
    after = infos['observation'].copy()
    np.testing.assert_array_equal(after[[0, 2]], before[[0, 2]])
    assert pool.seeds.tolist() == [10, 21, 12]
    old = OLD[env_id](render_mode='rgb_array')
    obs, _ = old.reset(seed=21)
    np.testing.assert_allclose(after[1, 0], np.asarray(obs), atol=1e-6)
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_masked_step_holds_the_other_envs(env_id):
    pool = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    pool.reset(seed=0)
    actions = np.full((3, 2), 0.1, np.float32)
    pool.step(actions)
    held = {k: np.copy(v) for k, v in pool._infos.items() if k != 'env_name'}
    mask = np.array([True, False, True])
    _, reward, terminated, truncated, infos = pool.step(actions, mask=mask)
    assert reward[1] == 0 and not terminated[1] and not truncated[1]
    for key, value in held.items():
        np.testing.assert_array_equal(infos[key][1], value[1], err_msg=key)
    assert infos['step_idx'][:, 0].tolist() == [2, 1, 2]
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_gym_make_matches_the_old_env(env_id):
    env = gym.make(env_id)
    old = gym.make(_old_id(env_id), render_mode='rgb_array')
    obs, info = env.reset(seed=4)
    old_obs, old_info = old.reset(seed=4)
    assert env.observation_space.contains(obs)
    np.testing.assert_allclose(obs, np.asarray(old_obs), atol=1e-5)
    assert set(info) == set(old_info)
    for key in old_info:
        assert np.shape(info[key]) == np.shape(old_info[key]), key
    action = np.full(2, 0.1, np.float32)
    obs, reward, terminated, truncated, info = env.step(action)
    old_obs, old_reward, *_ = old.step(action)
    np.testing.assert_allclose(obs, np.asarray(old_obs), atol=1e-5)
    assert isinstance(reward, float) and isinstance(terminated, bool)
    assert reward == pytest.approx(old_reward)
    assert env.render().shape == (NATIVE[env_id], NATIVE[env_id], 3)
    env.close()
    old.close()


def test_maze_goal_column_is_the_goal_frame():
    world = swm.World(MAZE, num_envs=2, image_shape=(500, 500))
    world.reset(seed=0)
    pool = world.envs
    goal = pool.env.render(pool.env.goal_render_state(pool._state))
    np.testing.assert_array_equal(world.infos['goal'][:, 0], goal.numpy())
    world.close()


def test_piecewise_deprecated_path():
    world = swm.World(PIECEWISE, num_envs=2, image_shape=(16, 16), grid_n=3)
    world.reset(seed=0)
    with pytest.warns(DeprecationWarning):
        env = world.envs.envs[1].unwrapped
    assert env.grid_n == 3 and env.BORDER_SIZE == 14 and env.IMG_SIZE == 224
    np.testing.assert_array_equal(
        env.variation_space['zones']['bias_8'].value,
        world.envs.variation_values()['zones.bias_8'][1],
    )
    np.testing.assert_array_equal(
        env.agent_position, world.infos['state'][1, 0]
    )
    world.close()


@pytest.mark.parametrize('env_id', IDS)
def test_collect_round_trip(env_id, tmp_path):
    world = swm.World(
        env_id, num_envs=2, image_shape=(32, 32), max_episode_steps=5
    )
    policy = (
        PiecewiseExpert(seed=0)
        if env_id == PIECEWISE
        else RandomPolicy(seed=0)
    )
    world.set_policy(policy)
    path = tmp_path / 'nav.lance'
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        world.collect(path, episodes=3, seed=0, progress=False)
    world.close()
    ds = swm.data.load_dataset(str(path))
    ep = ds.load_episode(0)
    assert len(ds.lengths) == 3
    assert tuple(ep['pixels'].shape[1:]) == (3, 32, 32)
    if env_id == MAZE:
        assert tuple(ep['goal'].shape[1:]) == (3, 32, 32)
    else:
        assert tuple(ep['state'].shape[1:]) == (2,)
