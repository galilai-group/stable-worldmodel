"""Craftax ids on stable-envs against the SWM wrappers they replace.

The old wrappers (``legacy/craftax.py``) step upstream Craftax, so they are
the reference for observations, rewards, flags, info columns and frames.
"""

import warnings

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.envs.snv import RECORDS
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
# The observation comes from a separate XLA program, so it can differ from
# the observation of the step by one float32 bit.
ATOL = 1e-6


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


def test_records():
    assert set(IDS) <= set(RECORDS)
    for env_id in IDS:
        assert gym.spec(env_id).entry_point.endswith('snv:SnvEnv')
    assert swm.envs.DISCRETE_WORLDS >= set(IDS)


@pytest.mark.parametrize('env_id', IDS)
def test_gym_make_matches_the_old_env(env_id):
    env = gym.make(env_id)
    old = OLD[env_id](render_mode='rgb_array')
    assert env.observation_space == old.observation_space
    assert env.action_space == old.action_space
    obs, info = env.reset(seed=3)
    old_obs, old_info = old.reset(seed=3)
    np.testing.assert_allclose(obs, old_obs, rtol=0, atol=ATOL)
    assert info['env_name'] == old_info['env_name']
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
def test_info_columns_match_the_old_env(env_id):
    kwargs = _world_kwargs(env_id)
    new = swm.World(env_id, num_envs=2, **kwargs)
    old = swm.World(_old_id(env_id), num_envs=2, **kwargs)
    assert isinstance(new.envs, SnvPool) and isinstance(old.envs, EnvPool)
    for world in (new, old):
        world.set_policy(RandomPolicy(seed=0))
        world.envs.reset(seed=0)
        world.infos = world.envs.step(world.policy.get_action(None))[-1]
    old_keys = set(old.infos) - {'render_time'}
    assert set(new.infos) == old_keys
    assert not any(k.startswith('Achievements/') for k in new.infos)
    for key in old_keys:
        if key == 'env_name':
            assert new.infos[key] == old.infos[key]
            continue
        assert np.shape(new.infos[key]) == np.shape(old.infos[key]), key
        assert new.infos[key].dtype == old.infos[key].dtype, key
    new.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_rollouts_match_the_old_env(env_id):
    kwargs = _world_kwargs(env_id)
    new = swm.World(env_id, num_envs=2, **kwargs)
    old = swm.World(_old_id(env_id), num_envs=2, **kwargs)
    _, a = new.envs.reset(seed=5)
    _, b = old.envs.reset(seed=5)
    np.testing.assert_allclose(
        a['observation'], b['observation'], rtol=0, atol=ATOL
    )
    for action in _actions(env_id, 40, 2):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _, reward, terminated, _, a = new.envs.step(action)
            _, old_reward, old_terminated, _, b = old.envs.step(action)
        np.testing.assert_allclose(
            a['observation'], b['observation'], rtol=0, atol=ATOL
        )
        np.testing.assert_array_equal(reward, old_reward)
        np.testing.assert_array_equal(terminated, old_terminated)
        if env_id in PIXELS:
            np.testing.assert_array_equal(
                new.envs.env.render().numpy(),
                np.stack([e.render() for e in old.envs.envs]),
            )
            # torchvision and PIL bilinear resizes round a few values apart.
            diff = a['pixels'].astype(int) - b['pixels'].astype(int)
            assert np.abs(diff).max() <= 1
    new.close()
    old.close()


@pytest.mark.parametrize('env_id', ['swm/CraftaxClassicSymbolic-v1'])
def test_symbolic_ids_draw_pixels(env_id):
    world = swm.World(env_id, num_envs=2, image_shape=(32, 32))
    _, infos = world.envs.reset(seed=0)
    assert infos['pixels'].shape == (2, 1, 32, 32, 3)
    assert infos['observation'].shape == (2, 1, 1345)
    world.close()


def test_seed_and_backend_arguments():
    pool = SnvPool(
        'swm/CraftaxClassicSymbolic-v1', num_envs=1, seed=7, backend='cpu'
    )
    assert pool.env.device.type == 'cpu'
    _, infos = pool.reset()
    old = legacy.CraftaxClassicSymbolicWrapper(seed=7)
    obs, _ = old.reset()
    np.testing.assert_allclose(
        infos['observation'][0, 0], obs, rtol=0, atol=ATOL
    )
    pool.close()
    with pytest.raises(NotImplementedError, match='cpu or cuda'):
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
