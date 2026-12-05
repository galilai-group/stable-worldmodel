"""The swm Craftax ids on stable-envs against the SWM wrappers they replace.

The old wrappers (``legacy/craftax.py``) step upstream Craftax, so they are
the reference for observations, rewards, flags, info and frames. The
same-state tests write the State of each new env into an old wrapper (the
upstream ``EnvState`` and the PRNG key) before each step, so each step
compares one transition from the same state.
"""

import importlib
import warnings

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel import spaces as swm_spaces
from stable_worldmodel.envs.snv import RECORDS, W8
from stable_worldmodel.policy import RandomPolicy
from stable_worldmodel.world import EnvPool, SnvPool

from .legacy import craftax as legacy

OLD = {
    'swm/CraftaxPixels-v1': legacy.CraftaxPixelsWrapper,
    'swm/CraftaxSymbolic-v1': legacy.CraftaxSymbolicWrapper,
    'swm/CraftaxClassicPixels-v1': legacy.CraftaxClassicPixelsWrapper,
    'swm/CraftaxClassicSymbolic-v1': legacy.CraftaxClassicSymbolicWrapper,
}
IDS = list(OLD)
PIXELS = [k for k in IDS if 'Pixels' in k]
FRAME = {
    'swm/CraftaxPixels-v1': (130, 110, 3),
    'swm/CraftaxSymbolic-v1': (130, 110, 3),
    'swm/CraftaxClassicPixels-v1': (63, 63, 3),
    'swm/CraftaxClassicSymbolic-v1': (63, 63, 3),
}
STEPS = 200
# Raw MSE (uint8 scale) of one native frame against the old frame of the
# same state. Each draws in its own XLA program, so a few pixels can be one
# level apart.
FRAME_MSE = 0.01
# The pixel observation comes from another XLA program than the old step,
# so it can differ from it by one float32 bit.
ATOL = 1e-6


def _mse(a, b):
    return float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())


def _old_id(env_id):
    old = env_id.replace('swm/', 'swm-test/Old')
    if old not in gym.registry:
        gym.register(id=old, entry_point=OLD[env_id])
    return old


def _world_kwargs(env_id):
    if env_id in PIXELS:
        return {'image_shape': (32, 32)}
    return {'add_pixels': False}


def _actions(env_id, steps, num_envs, seed=0):
    n = OLD[env_id]().action_space.n
    return np.random.default_rng(seed).integers(0, n, (steps, num_envs))


def _part(entry) -> str:
    for attr in ('name', 'idx', 'key'):
        if hasattr(entry, attr):
            return str(getattr(entry, attr))
    return str(entry)


def _write(old, pool, i):
    """Put the old wrapper in the state of env ``i`` of ``pool``."""
    import jax
    import jax.numpy as jnp

    def value(name, dtype, shape):
        v = pool.state[name][i].cpu().numpy()
        if np.dtype(dtype) == np.uint32:
            v = v.view(np.uint32)
        return jnp.asarray(v.reshape(shape), dtype)

    paths, tree = jax.tree_util.tree_flatten_with_path(old._state)
    leaves = [
        value(
            '.'.join(['engine', *(_part(p) for p in path)]),
            leaf.dtype,
            leaf.shape,
        )
        for path, leaf in paths
    ]
    old._state = jax.tree_util.tree_unflatten(tree, leaves)
    old._key = value('key', old._key.dtype, old._key.shape)


def test_records():
    assert set(IDS) <= set(RECORDS)
    for env_id in IDS:
        assert gym.spec(env_id).entry_point.endswith('snv:SnvEnv')
    assert swm.envs.DISCRETE_WORLDS >= set(IDS)


@pytest.mark.parametrize('env_id', IDS)
def test_same_state_rollout_matches_the_old_env(env_id):
    n = 4
    pool = SnvPool(env_id, num_envs=n)
    _, infos = pool.reset(seed=11)
    olds = [OLD[env_id](render_mode='rgb_array') for _ in range(n)]
    for old in olds:
        old.reset(seed=0)
    worst = {'observation': 0.0, 'frame': 0.0}
    frames_mse = []
    rewards = 0
    ended = np.zeros(n, bool)
    for action in _actions(env_id, STEPS, n, seed=4):
        for i, old in enumerate(olds):
            _write(old, pool, i)
        _, reward, terminated, _, infos = pool.step(action)
        frames = pool.env.render().numpy()
        for i, old in enumerate(olds):
            obs, old_reward, old_terminated, _, _ = old.step(action[i])
            error = np.abs(infos['observation'][i, 0] - obs).max()
            worst['observation'] = max(worst['observation'], float(error))
            assert reward[i] == np.float32(old_reward)
            assert bool(terminated[i]) == old_terminated
            rewards += old_reward > 0
            ended[i] |= old_terminated
            if env_id in PIXELS:
                frames_mse.append(_mse(frames[i], old.render()))
                worst['frame'] = max(worst['frame'], frames_mse[-1])
    print(
        f'{env_id} worst step error: {worst}, steps with a reward: '
        f'{rewards}, envs that ended: {int(ended.sum())}, mean frame MSE: '
        f'{np.mean(frames_mse or [0.0]):.6f}'
    )
    assert rewards > 0 and ended.any()
    assert worst['observation'] <= ATOL
    assert worst['frame'] < FRAME_MSE
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_gym_make_matches_the_old_env(env_id):
    env = gym.make(env_id)
    old = OLD[env_id](render_mode='rgb_array')
    assert env.observation_space == old.observation_space
    assert env.action_space == old.action_space
    obs, info = env.reset(seed=3)
    old_obs, old_info = old.reset(seed=3)
    np.testing.assert_allclose(obs, old_obs, rtol=0, atol=ATOL)
    assert info == old_info
    for action in _actions(env_id, 30, 1)[:, 0]:
        obs, reward, terminated, truncated, info = env.step(action)
        old_obs, old_reward, old_terminated, old_truncated, old_info = (
            old.step(action)
        )
        np.testing.assert_allclose(obs, old_obs, rtol=0, atol=ATOL)
        assert reward == old_reward
        assert (terminated, truncated) == (old_terminated, old_truncated)
        assert set(info) == set(old_info)
        for key, value in old_info.items():
            if key == 'env_name':
                assert info[key] == value
                continue
            assert type(info[key]) is type(value), key
            assert info[key].dtype == value.dtype, key
            assert info[key].shape == value.shape, key
            np.testing.assert_array_equal(info[key], value, err_msg=key)
    if env_id in PIXELS:
        np.testing.assert_array_equal(env.render(), old.render())
    env.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_gym_make_render_shape(env_id):
    env = gym.make(env_id)
    env.reset(seed=0)
    frame = env.render()
    assert frame.shape == FRAME[env_id] and frame.dtype == np.uint8
    env.close()


@pytest.mark.parametrize('env_id', IDS)
def test_info_columns_match_the_old_env(env_id):
    kwargs = _world_kwargs(env_id)
    new = swm.World(env_id, num_envs=2, **kwargs)
    old = swm.World(_old_id(env_id), num_envs=2, **kwargs)
    assert isinstance(new.envs, SnvPool) and isinstance(old.envs, EnvPool)
    for world in (new, old):
        world.set_policy(RandomPolicy(seed=0))
        world.envs.reset(seed=0)
        world.infos = world.envs.step(world.policy.get_action(None))[-1]
    assert set(new.infos) == set(old.infos)
    assert not any(k.startswith('Achievements/') for k in new.infos)
    for key in old.infos:
        if key == 'env_name':
            assert new.infos[key] == old.infos[key]
            continue
        assert np.shape(new.infos[key]) == np.shape(old.infos[key]), key
        assert new.infos[key].dtype == old.infos[key].dtype, key
    new.close()
    old.close()


@pytest.mark.parametrize(
    'image_shape, resample',
    [((224, 224), 'nearest'), ((224, 224), 'bilinear'), ((64, 64), None)],
)
@pytest.mark.parametrize('env_id', PIXELS)
def test_resized_pixels_against_the_old_world(env_id, image_shape, resample):
    kwargs = {'image_shape': image_shape, 'image_resample': resample}
    new = swm.World(env_id, num_envs=2, **kwargs)
    old = swm.World(_old_id(env_id), num_envs=2, **kwargs)
    _, a = new.envs.reset(seed=5)
    _, b = old.envs.reset(seed=5)
    errors = [_mse(a['pixels'], b['pixels'])]
    for action in _actions(env_id, 30, 2):
        a = new.envs.step(action)[-1]
        b = old.envs.step(action)[-1]
        np.testing.assert_allclose(
            a['observation'], b['observation'], rtol=0, atol=ATOL
        )
        errors.append(_mse(a['pixels'], b['pixels']))
        # torchvision and PIL bilinear resizes round a few values apart.
        diff = a['pixels'].astype(int) - b['pixels'].astype(int)
        assert np.abs(diff).max() <= 1
    print(
        f'{env_id} {image_shape} {resample} pixels MSE vs old SWM: '
        f'{np.mean(errors):.4f}'
    )
    new.close()
    old.close()


@pytest.mark.parametrize('shape', [(224, 224), (48, 40)])
def test_nearest_resize_matches_the_old_frames(shape):
    env_id = 'swm/CraftaxClassicPixels-v1'
    kwargs = {'image_shape': shape, 'image_resample': 'nearest'}
    new = swm.World(env_id, num_envs=2, **kwargs)
    old = swm.World(_old_id(env_id), num_envs=2, **kwargs)
    _, a = new.envs.reset(seed=1)
    _, b = old.envs.reset(seed=1)
    np.testing.assert_array_equal(a['pixels'], b['pixels'])
    for action in _actions(env_id, 5, 2):
        a = new.envs.step(action)[-1]
        b = old.envs.step(action)[-1]
        np.testing.assert_array_equal(a['pixels'], b['pixels'])
    new.close()
    old.close()


def test_symbolic_ids_draw_pixels():
    world = swm.World(
        'swm/CraftaxClassicSymbolic-v1', num_envs=2, image_shape=(32, 32)
    )
    _, infos = world.envs.reset(seed=0)
    assert infos['pixels'].shape == (2, 1, 32, 32, 3)
    assert infos['observation'].shape == (2, 1, 1345)
    world.close()


def test_seed_and_backend_arguments():
    pool = SnvPool(
        'swm/CraftaxClassicSymbolic-v1', num_envs=2, seed=7, backend='cpu'
    )
    assert pool.env.device.type == 'cpu'
    _, infos = pool.reset()
    for i in range(2):
        old = legacy.CraftaxClassicSymbolicWrapper(seed=7 + i)
        obs, _ = old.reset()
        np.testing.assert_array_equal(infos['observation'][i, 0], obs)
    pool.close()
    with pytest.raises(NotImplementedError, match='cpu or gpu'):
        SnvPool('swm/CraftaxClassicSymbolic-v1', num_envs=1, backend='tpu')


def test_partial_reset_and_masked_step():
    pool = SnvPool('swm/CraftaxClassicSymbolic-v1', num_envs=3)
    _, infos = pool.reset(seed=10)
    before = infos['observation'].copy()
    _, infos = pool.reset(seed=[None, 21, None], mask=np.array([0, 1, 0]))
    np.testing.assert_array_equal(infos['observation'][[0, 2]], before[[0, 2]])
    fresh = SnvPool('swm/CraftaxClassicSymbolic-v1', num_envs=3)
    _, fresh_infos = fresh.reset(seed=20)
    np.testing.assert_array_equal(
        infos['observation'][1], fresh_infos['observation'][1]
    )
    held = infos['observation'][1].copy()
    _, reward, terminated, _, infos = pool.step(
        np.array([1, 2, 3]), mask=np.array([True, False, True])
    )
    assert reward[1] == 0 and not terminated[1]
    np.testing.assert_array_equal(infos['observation'][1], held)
    assert infos['step_idx'][:, 0].tolist() == [1, 0, 1]
    pool.close()
    fresh.close()


def _discrete_leaf(pool):
    """A discrete variation leaf with more than one value."""
    for name in pool.adapter.variation.names():
        space = pool.adapter.variation.leaf_space(name)
        if hasattr(space, 'n') and space.n > 1:
            return name, space
    raise AssertionError('no discrete variation leaf')


def test_variation_space_and_columns():
    env_id = 'swm/CraftaxClassicSymbolic-v1'
    pool = SnvPool(env_id, num_envs=3)
    assert isinstance(pool.variation_space, swm_spaces.Dict)
    names = pool.adapter.variation.names()
    assert names and names == list(pool.env.variation_names)
    _, infos = pool.reset(seed=0, options={'variation': ['all']})
    start = {k: infos[f'variation.{k}'].copy() for k in names}
    for action in _actions(env_id, 6, 3):
        _, _, _, _, infos = pool.step(action)
    for k in names:
        np.testing.assert_array_equal(infos[f'variation.{k}'], start[k])
        np.testing.assert_array_equal(
            infos[f'variation.{k}'][:, 0], pool.variation_values()[k]
        )
    pool.close()


def test_init_value_sets_the_default_variation():
    env_id = 'swm/CraftaxClassicSymbolic-v1'
    probe = SnvPool(env_id, num_envs=1)
    name, space = _discrete_leaf(probe)
    probe.close()
    value = int(space.start) + int(space.n) - 1
    if value == space.init_value:
        value = int(space.start)
    pool = SnvPool(env_id, num_envs=2, init_value={name: value})
    pool.reset(seed=0)
    assert pool.variation_values()[name].tolist() == [value, value]
    pool.close()


def test_dataset_evaluation_raises_w8():
    import torch

    class Dataset:
        column_names = ['pixels', 'observation', 'action']

        def load_chunk(self, episodes, start, end):
            return [
                {
                    'pixels': torch.zeros(3, 3, 16, 16, dtype=torch.uint8),
                    'observation': np.zeros((3, 1345), np.float32),
                    'action': np.zeros((3,), np.int64),
                }
                for _ in episodes
            ]

    world = swm.World(
        'swm/CraftaxClassicSymbolic-v1', num_envs=2, image_shape=(16, 16)
    )
    world.set_policy(RandomPolicy(seed=0))
    with pytest.raises(NotImplementedError, match='W8') as error:
        world.evaluate(
            dataset=Dataset(),
            episodes_idx=[0, 1],
            start_steps=[0, 0],
            goal_offset=1,
            eval_budget=1,
        )
    assert W8 in str(error.value)
    world.close()


def test_old_import_path():
    from stable_worldmodel.envs.snv import SnvEnv

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        from stable_worldmodel.envs.craftax import craftax as old
    with pytest.warns(DeprecationWarning, match='deprecated'):
        importlib.reload(old)
    ref, _ = legacy.CraftaxClassicSymbolicWrapper(seed=7).reset()
    with pytest.warns(DeprecationWarning, match='CraftaxClassicSymbolic'):
        env = old.CraftaxClassicSymbolicWrapper(seed=7)
    assert isinstance(env, SnvEnv)
    obs, _ = env.reset()
    np.testing.assert_array_equal(obs, ref)
    env.close()
    with pytest.warns(DeprecationWarning, match='CraftaxWrapper'):
        env = old.CraftaxWrapper('Craftax-Classic-Symbolic-v1', (1345,), 7)
    assert isinstance(env, SnvEnv)
    obs, _ = env.reset()
    np.testing.assert_array_equal(obs, ref)
    env.close()
    with pytest.raises(NotImplementedError, match='CraftaxWrapper'):
        old.CraftaxWrapper('Craftax-Other-v1', (3,))


def test_craftax_env_is_the_upstream_env():
    env_id = 'swm/CraftaxClassicSymbolic-v1'
    ref = OLD[env_id]().craftax_env
    env = gym.make(env_id)
    upstream = env.unwrapped.craftax_env
    assert type(upstream) is type(ref)
    assert upstream.num_actions == ref.num_actions
    assert upstream is env.unwrapped.craftax_env
    env.close()
    world = swm.World(env_id, num_envs=2, add_pixels=False)
    with pytest.warns(DeprecationWarning, match='unwrapped'):
        unwrapped = world.envs.envs[1].unwrapped
    assert type(unwrapped.craftax_env) is type(ref)
    world.close()
