"""swm/SimplePointMaze-v0 and swm/Piecewise-v0 on stable-envs, compared
with the SWM envs that they replace.

The same-state tests write the new State into the old env before each step
and step both with the same action, so each step compares one transition
from the same state.
"""

import importlib
import warnings

import gymnasium as gym
import numpy as np
import pytest
import torch

import stable_worldmodel as swm
from stable_worldmodel import spaces as swm_spaces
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
STEPS = 200
FRAME_STEPS = 12
# Raw MSE (uint8 scale) against the old renderer, same states. Piecewise
# draws the same pixels; SimplePointMaze draws without Matplotlib.
FRAME_MSE = {MAZE: 4.0, PIECEWISE: 0.01}
# Drawn walls can touch the left edge of the arena, where stable-envs and
# Matplotlib fill one pixel column differently.
DRAWN_WALLS_FRAME_MSE = 8.0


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


def _mse(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.mean((a - b) ** 2))


def _install(old, values, i):
    """Give the old env the variation of env ``i``."""
    for name in old.variation_space.names():
        node = get_in(old.variation_space, name.split('.'))
        value = np.asarray(values[name][i])
        if isinstance(node, gym.spaces.Discrete):
            node._value = int(value.reshape(-1)[0])
        else:
            node._value = value.astype(node.dtype).reshape(node.shape)


def _sync(env_id, old, pool, i):
    """Put the old env in the state of env ``i``."""
    agent = pool.state.agent.position[i].cpu().numpy().astype(np.float32)
    if env_id == MAZE:
        old.state = agent.copy()
        old.variation_space['agent']['position']._value = agent.copy()
        return
    target = pool.state.target.position[i].cpu().numpy()
    old.agent_position = torch.as_tensor(agent, dtype=torch.float32)
    old.target_position = torch.as_tensor(target, dtype=torch.float32)


def _olds(env_id, pool, **kwargs):
    """One old env per env of ``pool``, with the variation of that env."""
    olds = []
    for i in range(pool.num_envs):
        old = OLD[env_id](render_mode='rgb_array', **kwargs)
        old.reset(seed=0)
        _install(old, pool.variation_values(), i)
        _sync(env_id, old, pool, i)
        olds.append(old)
    return olds


class _MazePolicy:
    """Goes to the goal at full speed, with noise, so that it reaches the
    goal and runs into walls. With ``aim='wall'`` it goes to the centre of
    the first wall instead, so that it runs into that wall."""

    def __init__(self, pool, seed, aim='goal'):
        self.pool = pool
        self.aim = aim
        self.rng = np.random.default_rng(seed)

    def get_action(self, infos):
        agent = self.pool.state.agent.position.cpu().numpy()
        if self.aim == 'wall':
            values = self.pool.variation_values()
            corner = values['walls.positions'][:, 0]
            target = corner + values['walls.shape'][:, 0] / 2
        else:
            target = self.pool.state.goal.position.cpu().numpy()
        noise = self.rng.normal(0.0, 0.15, agent.shape)
        return np.clip(target - agent + noise, -0.2, 0.2).astype(np.float32)


def _policy(env_id, pool, seed, aim='goal'):
    if env_id == MAZE:
        return _MazePolicy(pool, seed, aim)
    policy = PiecewiseExpert(action_noise=0.5, seed=seed)
    policy.set_env(pool)
    return policy


def _blocked(pool, before, after, action, i) -> bool:
    """Whether a wall stopped a move that stays in the arena."""
    speed = pool.variation_values()['agent.speed'][i]
    move = speed * np.clip(action, -0.2, 0.2)
    inside = bool(((before + move >= 0) & (before + move <= 5)).all())
    return inside and np.abs(move).max() > 1e-4 and (before == after).all()


def _rollout(env_id, pool, steps, seed, options=None, aim='goal', **kwargs):
    """Step ``pool`` and one old env per env from the same states.

    Returns the largest error of each compared value, the frame MSE of
    the first steps, the number of terminations and the number of steps
    that a wall blocked (SimplePointMaze).
    """
    _, infos = pool.reset(seed=seed, options=options)
    olds = _olds(env_id, pool, **kwargs)
    policy = _policy(env_id, pool, seed, aim)
    worst, frames = {}, []
    terminations = blocked = 0
    for k in range(steps):
        for i, old in enumerate(olds):
            _sync(env_id, old, pool, i)
        before = pool.state.agent.position.cpu().numpy().copy()
        action = policy.get_action(infos)
        _, reward, terminated, _, infos = pool.step(action)
        after = pool.state.agent.position.cpu().numpy()
        new_frames = pool.env.render().numpy() if k < FRAME_STEPS else None
        for i, old in enumerate(olds):
            obs, old_reward, old_terminated, _, info = old.step(action[i])
            errors = {
                'observation': np.abs(
                    infos['observation'][i, 0] - np.asarray(obs)
                ).max(),
                'reward': abs(float(reward[i]) - old_reward),
            }
            if env_id == PIECEWISE:
                errors['distance_to_target'] = abs(
                    infos['distance_to_target'][i, 0]
                    - info['distance_to_target']
                )
                for key in ('proprio', 'state', 'goal_state'):
                    errors[key] = np.abs(infos[key][i, 0] - info[key]).max()
            for name, v in errors.items():
                worst[name] = max(worst.get(name, 0.0), float(v))
            assert bool(terminated[i]) == bool(old_terminated)
            terminations += bool(old_terminated)
            if env_id == MAZE:
                blocked += _blocked(pool, before[i], after[i], action[i], i)
            if new_frames is not None:
                frames.append(_mse(new_frames[i], old.render()))
    for old in olds:
        old.close()
    return worst, float(np.mean(frames)), terminations, blocked


@pytest.mark.parametrize('env_id', IDS)
def test_same_state_rollout_matches_the_old_env(env_id):
    pool = SnvPool(env_id, num_envs=4)
    worst, mse, terminations, blocked = _rollout(env_id, pool, STEPS, 3)
    print(
        f'{env_id} worst step error: {worst}, frame MSE at '
        f'{NATIVE[env_id]}: {mse:.4f}, terminations: {terminations}, '
        f'blocked steps: {blocked}'
    )
    assert terminations > 0
    if env_id == MAZE:
        assert blocked > 0
    assert max(worst.values()) < 1e-5, worst
    assert mse < FRAME_MSE[env_id]
    pool.close()


@pytest.mark.parametrize(
    'env_id, kwargs, options, aim',
    [
        (MAZE, {'show_goal': False}, None, 'goal'),
        (
            MAZE,
            {
                'max_walls': 8,
                'min_walls': 3,
                'wall_min_size': 0.3,
                'wall_max_size': 1.0,
            },
            {'variation': ['walls', 'agent.position']},
            'wall',
        ),
        (PIECEWISE, {'grid_n': 3, 'render_target': True}, None, 'goal'),
    ],
    ids=['show_goal', 'walls', 'grid_n'],
)
def test_settings_rollout_matches_the_old_env(env_id, kwargs, options, aim):
    pool = SnvPool(env_id, num_envs=3, **kwargs)
    worst, mse, terminations, blocked = _rollout(
        env_id, pool, STEPS, 5, options, aim, **kwargs
    )
    print(
        f'{env_id} {kwargs} worst: {worst}, frame MSE: {mse:.4f}, '
        f'terminations: {terminations}, blocked steps: {blocked}'
    )
    if env_id == MAZE:
        assert blocked > 0
    else:
        assert terminations > 0
    assert max(worst.values()) < 1e-5, worst
    assert mse < (DRAWN_WALLS_FRAME_MSE if options else FRAME_MSE[env_id])
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_world_uses_one_batched_env(env_id):
    world = swm.World(env_id, num_envs=3, image_shape=(32, 32))
    assert isinstance(world.envs, SnvPool)
    assert world.envs.action_space.shape == (3, 2)
    assert isinstance(world.envs.variation_space, swm_spaces.Dict)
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
    assert set(new.infos) == set(old.infos)
    for key in old.infos:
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
    olds = [OLD[env_id](render_mode='rgb_array') for _ in range(n)]
    obs = [env.reset(seed=5 + i)[0] for i, env in enumerate(olds)]
    np.testing.assert_allclose(
        infos['observation'][:, 0], np.stack(obs), rtol=0, atol=1e-5
    )
    high = 0.3 if env_id == MAZE else 1.2
    rng = np.random.default_rng(0)
    for _ in range(steps):
        action = rng.uniform(-high, high, (n, 2)).astype(np.float32)
        _, reward, terminated, _, infos = pool.step(action)
        outs = [env.step(a) for env, a in zip(olds, action, strict=True)]
        for key in keys:
            if key == 'observation':
                old = np.stack([np.asarray(o[0]) for o in outs])
            else:
                old = np.stack([np.asarray(o[4][key]) for o in outs])
            np.testing.assert_allclose(
                infos[key][:, 0], old, rtol=0, atol=1e-4, err_msg=key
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
    assert sorted(new.envs.variation_space.names()) == sorted(
        spaces[0].names()
    )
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
        assert column.dtype == expected.dtype, leaf
        np.testing.assert_allclose(
            column.astype(np.float64),
            expected.astype(np.float64),
            rtol=0,
            atol=1e-5,
            err_msg=leaf,
        )
    new.close()
    old.close()


def test_piecewise_reset_columns_equal_the_stable_envs_outputs():
    """The reset row of the observation and of ``distance_to_target``
    copies the stable-envs task outputs, which stable-envs gives for a
    State only in a step; this checks the copy against them."""
    pool = SnvPool(PIECEWISE, num_envs=8)
    for seed in range(4):
        _, infos = pool.reset(seed=seed, options={'variation': ['all']})
        out = pool.env._outputs(pool.env.get_state())
        np.testing.assert_array_equal(
            infos['observation'][:, 0], out['observation'].numpy()
        )
        np.testing.assert_array_equal(
            infos['distance_to_target'][:, 0],
            out['info', 'distance_to_target'].numpy(),
        )
        for key in ('proprio', 'state', 'goal_state'):
            np.testing.assert_array_equal(
                infos[key][:, 0], out['info', key].numpy(), err_msg=key
            )
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_init_value_of_the_start_is_drawn_by_a_default_reset(env_id):
    """As in the SWM envs, an ``init_value`` of ``agent.position`` is
    the start only on resets that do not draw it: a reset without the
    ``variation`` option draws the start."""
    start = [0.3, 0.4] if env_id == MAZE else [30.0, 40.0]
    init_value = {'agent.position': np.array(start, np.float32)}
    pool = SnvPool(env_id, num_envs=3, init_value=init_value)
    plain = SnvPool(env_id, num_envs=3)
    _, infos = pool.reset(seed=6)
    _, want = plain.reset(seed=6)
    drawn = infos['observation'][:, 0, :2]
    np.testing.assert_array_equal(drawn, want['observation'][:, 0, :2])
    assert not np.allclose(drawn, start)
    if env_id == PIECEWISE:
        olds, _ = _old_envs(env_id, 3, 6, init_value=init_value)
        old = np.stack([env.agent_position.numpy() for env in olds])
        np.testing.assert_allclose(drawn, old, rtol=0, atol=1e-6)
    _, infos = pool.reset(seed=6, options={'variation': []})
    np.testing.assert_allclose(
        infos['observation'][:, 0, :2], [start] * 3, rtol=0, atol=1e-6
    )
    pool.close()
    plain.close()


@pytest.mark.parametrize('env_id', IDS)
def test_reset_leaf_columns_hold_the_start(env_id):
    world = swm.World(env_id, num_envs=3, image_shape=(8, 8))
    world.set_policy(RandomPolicy(seed=0))
    world.reset(seed=4, options={'variation': ['agent']})
    start = world.infos['observation'][:, 0, :2].copy()
    column = world.infos['variation.agent.position'][:, 0].copy()
    np.testing.assert_allclose(column, start, atol=1e-6)
    for _ in range(10):
        world.infos = world.envs.step(world.policy.get_action(world.infos))[-1]
    assert not np.allclose(world.infos['observation'][:, 0, :2], start)
    np.testing.assert_array_equal(
        world.infos['variation.agent.position'][:, 0], column
    )
    world.close()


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
def test_seeded_frames_match_the_old_env(env_id, kwargs, options):
    n = 3
    size = NATIVE[env_id]
    world = swm.World(env_id, num_envs=n, image_shape=(size, size), **kwargs)
    world.reset(seed=11, options=options)
    pool = world.envs
    olds, old_infos = _old_envs(env_id, n, 11, options, **kwargs)
    errors = {}
    high = 0.3 if env_id == MAZE else 1.2
    rng = np.random.default_rng(0)
    for t in range(4):
        if t:
            action = rng.uniform(-high, high, (n, 2)).astype(np.float32)
            pool.step(action)
            for env, a in zip(olds, action, strict=True):
                env.step(a)
        new = pool.env.render().cpu().numpy()
        old = np.stack([env.render() for env in olds])
        assert new.shape == old.shape == (n, size, size, 3)
        errors[f'pixels_{t}'] = _mse(new, old)
    if env_id == MAZE:
        old_goal = np.stack([info['goal'] for info in old_infos])
        errors['goal'] = _mse(world.infos['goal'][:, 0], old_goal)
    print(f'MSE {env_id} {kwargs} {options}: {errors}')
    assert max(errors.values()) < FRAME_MSE[env_id], errors
    for env in olds:
        env.close()
    world.close()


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
    rng = np.random.default_rng(0)
    for _ in range(10):
        action = rng.uniform(-1.2, 1.2, (n, 2)).astype(np.float32)
        _, _, _, _, infos = pool.step(action)
        old = np.stack(
            [
                env.step(a)[4]['state']
                for env, a in zip(olds, action, strict=True)
            ]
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
    _, infos = pool.reset(
        seed=0,
        options=[
            {'state': [50.0, 60.0], 'target_state': [90.0, 90.0]},
            {'state': [70.0, 80.0], 'target_state': [30.0, 40.0]},
        ],
    )
    np.testing.assert_allclose(
        infos['state'][:, 0], [[50.0, 60.0], [70.0, 80.0]]
    )
    np.testing.assert_allclose(
        infos['goal_state'][:, 0], [[90.0, 90.0], [30.0, 40.0]]
    )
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


def _snv_leaf(pool, path):
    """Values of a stable-envs variation leaf of every env."""
    layout = {p: (o, w) for p, o, w in pool.env.variation_space.flat_layout()}
    offset, width = layout[path]
    return pool.env.get_variation()[:, offset : offset + width].cpu().numpy()


def test_maze_show_goal_with_init_value():
    pool = SnvPool(
        MAZE,
        num_envs=2,
        show_goal=False,
        init_value={'agent.color': [1, 2, 3], 'agent.speed': 0.5},
    )
    pool.reset(seed=0, options={'variation': ['all']})
    np.testing.assert_array_equal(_snv_leaf(pool, 'rendering.show_goal'), 0)
    pool.reset(seed=0, options={'variation': ['walls']})
    np.testing.assert_array_equal(_snv_leaf(pool, 'rendering.show_goal'), 0)
    values = pool.variation_values()
    np.testing.assert_array_equal(values['agent.color'], [[1, 2, 3]] * 2)
    np.testing.assert_allclose(values['agent.speed'], [0.5, 0.5])
    assert pool.state.show_goal is False
    assert 'rendering.show_goal' not in pool.variation_space.names()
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
    np.testing.assert_allclose(_snv_leaf(pool, 'agent.speed'), 0.5)
    assert values['agent.radius'].shape == (2,)
    assert pool.variation_space['agent']['radius'].shape == ()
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
    _, _, _, _, infos = pool.step(actions)
    held = {k: np.copy(v) for k, v in infos.items() if k != 'env_name'}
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
    old_obs, old_reward, *_, old_info = old.step(action)
    np.testing.assert_allclose(obs, np.asarray(old_obs), atol=1e-5)
    assert set(info) == set(old_info)
    assert isinstance(reward, float) and isinstance(terminated, bool)
    assert reward == pytest.approx(old_reward)
    assert env.render().shape == (NATIVE[env_id], NATIVE[env_id], 3)
    env.close()
    old.close()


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


class _Dataset:
    """Episodes with the columns of a SimplePointMaze or Piecewise
    dataset. Every SimplePointMaze position keeps the goal disc clear of
    the default walls, which start at x = 1."""

    def __init__(self, env_id):
        self.env_id = env_id
        self.column_names = ['pixels', 'action']
        if env_id == MAZE:
            self.column_names.append('observation')
        else:
            self.column_names += ['state', 'proprio']

    def position(self, episode, t):
        if self.env_id == MAZE:
            return [0.3 + 0.1 * episode + 0.02 * t, 0.4 + 0.1 * episode]
        return [40.0 + 10 * episode + t, 60.0 + 5 * episode]

    def load_chunk(self, episodes, start, end):
        out = []
        for e, s0, s1 in zip(episodes, start, end, strict=True):
            steps = range(int(s0), int(s1))
            n = len(steps)
            positions = np.array(
                [self.position(int(e), t) for t in steps], np.float32
            )
            row = {
                'pixels': torch.zeros(n, 3, 16, 16, dtype=torch.uint8),
                'action': np.zeros((n, 2), np.float32),
            }
            if self.env_id == MAZE:
                row['observation'] = positions
            else:
                row['state'] = row['proprio'] = positions
            out.append(row)
        return out


@pytest.mark.parametrize('env_id', IDS)
def test_dataset_evaluation_with_several_envs(env_id):
    n = 3
    world = swm.World(
        env_id, num_envs=n, image_shape=(16, 16), max_episode_steps=4
    )
    policy = (
        PiecewiseExpert(seed=0)
        if env_id == PIECEWISE
        else RandomPolicy(seed=0)
    )
    world.set_policy(policy)
    seen = {}
    reset = world.reset

    def spy(seed=None, options=None):
        reset(seed=seed, options=options)
        seen['start'] = world.infos['observation'][:, 0, :2].copy()
        if env_id == MAZE:
            seen['goal'] = world.envs.variation_values()['goal.position']
        else:
            seen['goal'] = world.infos['goal_state'][:, 0].copy()
        seen['goal'] = seen['goal'].copy()

    world.reset = spy
    dataset = _Dataset(env_id)
    episodes, starts = [2, 0, 1], [0, 1, 0]
    results = world.evaluate(
        dataset=dataset,
        episodes_idx=episodes,
        start_steps=starts,
        goal_offset=2,
        eval_budget=2,
    )
    init = [dataset.position(e, t) for e, t in zip(episodes, starts)]
    goal = [dataset.position(e, t + 2) for e, t in zip(episodes, starts)]
    np.testing.assert_allclose(seen['start'], init, rtol=0, atol=1e-6)
    np.testing.assert_allclose(seen['goal'], goal, rtol=0, atol=1e-6)
    assert results['episode_successes'].shape == (n,)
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


@pytest.mark.parametrize(
    'module, name, env_id',
    [
        (
            'stable_worldmodel.envs.simple_point_maze',
            'SimplePointMazeEnv',
            MAZE,
        ),
        (
            'stable_worldmodel.envs.piecewise.piecewise_env',
            'PiecewiseEnv',
            PIECEWISE,
        ),
    ],
)
def test_old_env_modules_are_deprecated_shims(module, name, env_id):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        shim = importlib.import_module(module)
    with pytest.warns(DeprecationWarning, match='deprecated'):
        importlib.reload(shim)
    with pytest.warns(DeprecationWarning, match=name):
        env = getattr(shim, name)(render_mode='rgb_array')
    new = gym.make(env_id)
    obs, _ = env.reset(seed=1)
    want, _ = new.reset(seed=1)
    np.testing.assert_array_equal(obs, want)
    assert env.render().shape == (NATIVE[env_id], NATIVE[env_id], 3)
    env.close()
    new.close()


def test_old_env_classes_take_the_old_positional_arguments():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        from stable_worldmodel.envs.piecewise.piecewise_env import (
            PiecewiseEnv as NewPiecewise,
        )
        from stable_worldmodel.envs.simple_point_maze import (
            SimplePointMazeEnv as NewMaze,
        )

        piecewise = NewPiecewise('rgb_array', True, 3)
        maze = NewMaze(8, 3, 0.3, 1.0, None, False)
    piecewise.reset(seed=0)
    assert piecewise.unwrapped.grid_n == 3
    assert bool(piecewise.unwrapped.render_target_flag)
    maze.reset(seed=0)
    assert maze.unwrapped.max_walls == 8 and maze.unwrapped.min_walls == 3
    assert not maze.unwrapped.show_goal
    assert maze.render().shape == (NATIVE[MAZE], NATIVE[MAZE], 3)
    piecewise.close()
    maze.close()


def test_old_expert_import_path():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        from stable_worldmodel.envs.piecewise import expert_policy
    with pytest.warns(DeprecationWarning, match='deprecated'):
        importlib.reload(expert_policy)
    assert expert_policy.ExpertPolicy is PiecewiseExpert
