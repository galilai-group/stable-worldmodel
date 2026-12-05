"""swm/PFRocketLanding-v0 on stable-envs against the SWM env it replaces.

The old env (``legacy/rocket_landing.py``) steps PyFlyt and PyBullet. The
default stable-envs backend steps a Numba port of them, which agrees with
PyBullet in free flight and approximates the contacts, so the comparisons
stop before the rocket lands.
"""

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.envs.snv import RECORDS
from stable_worldmodel.policy import RandomPolicy
from stable_worldmodel.world import EnvPool, SnvPool

pytest.importorskip('PyFlyt')

from .legacy import rocket_landing as legacy  # noqa: E402

ENV_ID = 'swm/PFRocketLanding-v0'


def _old_id(**kwargs):
    old = 'swm-test/OldPFRocketLanding-v0'
    if old not in gym.registry:
        gym.register(id=old, entry_point=legacy.RocketLandingEnv)
    return old


def _pair(num_envs=2, **kwargs):
    new = swm.World(ENV_ID, num_envs=num_envs, image_shape=(32, 32), **kwargs)
    old = swm.World(
        _old_id(), num_envs=num_envs, image_shape=(32, 32), **kwargs
    )
    assert isinstance(new.envs, SnvPool) and isinstance(old.envs, EnvPool)
    return new, old


def _actions(space, steps, seed=0):
    space.seed(seed)
    return [space.sample() for _ in range(steps)]


def _rollout(pool, actions, **reset):
    _, infos = pool.reset(**reset)
    out = [{'observation': np.copy(infos['observation'])}]
    for action in actions:
        _, reward, terminated, truncated, infos = pool.step(action)
        out.append(
            {
                'observation': np.copy(infos['observation']),
                'reward': reward.copy(),
                'terminated': terminated.copy(),
                'truncated': truncated.copy(),
            }
        )
    return out


def _assert_close(new, old, rtol=1e-6, atol=1e-6):
    assert len(new) == len(old)
    for t, (a, b) in enumerate(zip(new, old)):
        for key in b:
            np.testing.assert_allclose(
                a[key], b[key], rtol=rtol, atol=atol, err_msg=f'{key} {t}'
            )


def test_record():
    assert ENV_ID in RECORDS
    assert gym.spec(ENV_ID).entry_point.endswith('snv:SnvEnv')


def test_gym_make_matches_the_old_env():
    env = gym.make(ENV_ID)
    old = gym.make(_old_id(), render_mode='rgb_array')
    assert env.observation_space == old.observation_space
    assert env.action_space == old.action_space
    obs, info = env.reset(seed=3)
    old_obs, old_info = old.reset(seed=3)
    np.testing.assert_allclose(obs, old_obs, rtol=1e-9, atol=1e-9)
    assert set(info) == set(old_info)
    assert info['goal'].shape == old_info['goal'].shape == (480, 480, 3)
    assert env.render().shape == old.render().shape
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    old_obs, old_reward, *_, old_info = old.step(action)
    np.testing.assert_allclose(obs, old_obs, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(reward, old_reward, rtol=1e-6, atol=1e-6)
    assert set(info) == set(old_info)
    for key, value in old_info.items():
        assert type(info[key]) is type(value), key
        if not isinstance(value, np.ndarray):
            assert info[key] == value, key
    env.close()
    old.close()


def test_info_columns_match_the_old_env():
    new, old = _pair()
    for world in (new, old):
        world.set_policy(RandomPolicy(seed=0))
        world.envs.reset(seed=0)
        world.infos = world.envs.step(world.policy.get_action(None))[-1]
    old_keys = set(old.infos) - {'render_time'}
    assert set(new.infos) == old_keys
    for key in old_keys:
        assert np.shape(new.infos[key]) == np.shape(old.infos[key]), key
        assert new.infos[key].dtype == old.infos[key].dtype, key
    new.close()
    old.close()


@pytest.mark.parametrize(
    'options',
    [None, {'accelerate_drop': False}, {'randomize_drop': True}],
)
def test_free_flight_matches_the_old_env(options):
    new, old = _pair()
    actions = _actions(new.envs.action_space, 100, seed=1)
    _assert_close(
        _rollout(new.envs, actions, seed=7, options=options),
        _rollout(old.envs, actions, seed=7, options=options),
    )
    new.close()
    old.close()


def test_constructor_arguments_match_the_old_env():
    kwargs = {
        'agent_hz': 20,
        'max_duration_seconds': 3.0,
        'sparse_reward': True,
        'ceiling': 400.0,
    }
    new, old = _pair(max_episode_steps=None, **kwargs)
    actions = _actions(new.envs.action_space, 60, seed=2)
    a = _rollout(new.envs, actions, seed=0)
    b = _rollout(old.envs, actions, seed=0)
    _assert_close(a, b)
    truncated = [
        t for t, step in enumerate(b[1:], 1) if step['truncated'].any()
    ]
    assert truncated and truncated[0] == 60
    new.close()
    old.close()


def test_start_variation_matches_the_old_env():
    values = {
        'environment.start_height_ratio': np.float32(0.8),
        'environment.start_horizontal_offset': np.array(
            [1.0, -0.5], np.float32
        ),
        'environment.start_tilt': np.array([0.1, -0.05], np.float32),
    }
    new, old = _pair()
    options = {'variation_values': values}
    actions = _actions(new.envs.action_space, 60, seed=3)
    _assert_close(
        _rollout(new.envs, actions, seed=1, options=options),
        _rollout(old.envs, actions, seed=1, options=options),
    )
    new.close()
    old.close()


def test_unsupported_arguments_raise():
    with pytest.raises(ValueError, match='quaternion'):
        SnvPool(ENV_ID, num_envs=1, angle_representation='euler')
    with pytest.raises(ValueError, match='square'):
        SnvPool(ENV_ID, num_envs=1, render_resolution=(480, 320))
    with pytest.raises(NotImplementedError, match='rgb_array'):
        SnvPool(ENV_ID, num_envs=1, render_mode='human')


def test_render_resolution_sets_the_frame_size():
    pool = SnvPool(
        ENV_ID, num_envs=2, image_shape=(32, 32), render_resolution=(96, 96)
    )
    _, infos = pool.reset(seed=0)
    assert pool.env.frame_spec.shape == (96, 96, 3)
    assert infos['pixels'].shape == (2, 1, 32, 32, 3)
    pool.close()


def test_goal_is_the_goal_render_state():
    from torchvision.transforms.v2.functional import resize

    pool = SnvPool(ENV_ID, num_envs=2, image_shape=(64, 64))
    _, infos = pool.reset(seed=0, options={'variation': ['rocket', 'pad']})
    assert pool.env.frame_spec.shape == (480, 480, 3)
    goal = pool.env.render(pool.env.goal_render_state(pool._state))
    goal = resize(goal.permute(0, 3, 1, 2), [64, 64], antialias=True)
    np.testing.assert_array_equal(
        infos['goal'][:, 0], goal.permute(0, 2, 3, 1).numpy()
    )
    pool.close()


@pytest.mark.parametrize('names', [['all'], ['rocket'], ['pad.color']])
def test_sampled_variation(names):
    world = swm.World(ENV_ID, num_envs=4, image_shape=(16, 16))
    world.set_policy(RandomPolicy(seed=0))
    world.reset(seed=0, options={'variation': names})
    values = world.envs.variation_values()
    leaves = [
        n
        for n in world.envs.env.variation_names
        if names == ['all']
        or n in names
        or any(n.startswith(k + '.') for k in names)
    ]
    assert leaves
    for name in leaves:
        np.testing.assert_array_equal(
            world.infos[f'variation.{name}'][:, 0], values[name]
        )
    old = legacy.RocketLandingEnv()
    for name in leaves:
        leaf = swm.utils.get_in(old.variation_space, name.split('.'))
        assert values[name].dtype == np.asarray(leaf.value).dtype, name
    old.close()
    world.close()


def test_partial_reset_starts_the_seeded_episode():
    pool = SnvPool(ENV_ID, num_envs=3)
    _, infos = pool.reset(seed=10)
    before = infos['observation'].copy()
    _, infos = pool.reset(seed=[None, 21, None], mask=np.array([0, 1, 0]))
    after = infos['observation'].copy()
    np.testing.assert_array_equal(after[[0, 2]], before[[0, 2]])
    fresh = SnvPool(ENV_ID, num_envs=3)
    _, infos = fresh.reset(seed=20)
    np.testing.assert_array_equal(after[1], infos['observation'][1])
    pool.close()
    fresh.close()


def test_action_column_is_float64():
    pool = SnvPool(ENV_ID, num_envs=2)
    _, infos = pool.reset(seed=0)
    assert infos['action'].dtype == np.float64
    assert pool.single_action_space.dtype == np.float64
    pool.close()
