"""swm/PushT-Discrete-v1 on stable-envs against the old SWM env."""

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.envs.quantizer import PolarQuantizer
from stable_worldmodel.policy import RandomPolicy
from stable_worldmodel.world import EnvPool, SnvPool

from .legacy.pusht_discrete import PushTDiscrete

ID = 'swm/PushT-Discrete-v1'


def _old_id():
    old = 'swm-test/OldPushT-Discrete-v1'
    if old not in gym.registry:
        gym.register(id=old, entry_point=PushTDiscrete)
    return old


def test_record():
    assert gym.spec(ID).entry_point.endswith('snv:SnvEnv')
    assert ID in swm.envs.DISCRETE_WORLDS


def test_spaces_match_the_old_env():
    env = gym.make(ID)
    old = gym.make(_old_id())
    assert env.action_space == old.action_space
    assert env.action_space == gym.spaces.MultiDiscrete([16, 16])
    assert env.observation_space == old.observation_space
    env.close()
    old.close()


def test_info_columns_match_the_old_env():
    new = swm.World(ID, num_envs=2, image_shape=(32, 32))
    old = swm.World(_old_id(), num_envs=2, image_shape=(32, 32))
    assert isinstance(new.envs, SnvPool) and isinstance(old.envs, EnvPool)
    for world in (new, old):
        world.set_policy(RandomPolicy(seed=0))
        world.reset(seed=0)
        np.testing.assert_array_equal(
            world.infos['action'], np.iinfo(np.int64).min
        )
        world.infos = world.envs.step(world.policy.get_action(world.infos))[-1]
    old_keys = set(old.infos) - {'render_time'}
    assert set(new.infos) == old_keys
    for key in old_keys:
        if key == 'env_name':
            assert new.infos[key] == old.infos[key]
            continue
        assert np.shape(new.infos[key]) == np.shape(old.infos[key]), key
        assert np.asarray(new.infos[key]).dtype == (
            np.asarray(old.infos[key]).dtype
        ), key
    new.close()
    old.close()


def test_gym_make_info_matches_the_old_env():
    infos = {}
    for name in (ID, _old_id()):
        env = gym.make(name)
        env.reset(seed=0)
        infos[name] = env.step(np.array([3, 5]))[-1]
        env.close()
    new, old = infos[ID], infos[_old_id()]
    assert set(new) == set(old)
    for key, value in old.items():
        if isinstance(value, np.ndarray):
            assert new[key].dtype == value.dtype, key
            assert new[key].shape == value.shape, key


def test_actions_are_the_polar_bins():
    pool = SnvPool(ID, num_envs=2)
    pool.reset(seed=0)
    before = pool.state.agent.position.cpu().numpy().copy()
    _, _, _, _, infos = pool.step(np.array([[0, 0], [15, 4]]))
    assert infos['action'].dtype == np.int64
    np.testing.assert_array_equal(infos['action'][:, 0], [[0, 0], [15, 4]])
    moved = pool.state.agent.position.cpu().numpy() - before
    assert (np.abs(moved) > 0).any()
    pool.close()


def test_quantizer_is_a_constant():
    world = swm.World(ID, num_envs=2, image_shape=(8, 8))
    world.reset(seed=0)
    quantizer = world.envs.state.quantizer
    assert isinstance(quantizer, PolarQuantizer)
    assert quantizer.action_shape == (16, 16)
    assert world.envs.state[1].quantizer is quantizer
    env = gym.make(ID)
    env.reset(seed=0)
    assert env.unwrapped.quantizer.action_shape == (16, 16)
    env.close()
    world.close()


def test_default_settings_are_accepted():
    pool = SnvPool(
        ID,
        num_envs=1,
        quantizer=PolarQuantizer(16, 16, max_action_distance=1.0),
        block_cog=None,
        damping=None,
        relative=True,
        init_value=None,
    )
    pool.reset(seed=0)
    pool.close()


@pytest.mark.parametrize(
    'kwargs',
    [
        {'quantizer': PolarQuantizer(8, 8, max_action_distance=1.0)},
        {'block_cog': (0.0, 0.0)},
        {'damping': 0.5},
        {'relative': False},
    ],
)
def test_unsupported_settings_raise(kwargs):
    with pytest.raises(NotImplementedError):
        SnvPool(ID, num_envs=1, **kwargs)


def test_init_value_sets_the_default_variation():
    color = np.array([10, 200, 30], dtype=np.uint8)
    pool = SnvPool(ID, num_envs=2, init_value={'background.color': color})
    pool.reset(seed=0)
    old = PushTDiscrete(init_value={'background.color': color})
    old.reset(seed=0)
    np.testing.assert_array_equal(
        pool.variation_values()['background.color'][0],
        old.variation_space['background']['color'].value,
    )
    pool.close()
    old.close()
