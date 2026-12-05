"""swm/PFRocketLanding-v0 on stable-envs against the SWM env it replaces.

The old env (``legacy/rocket_landing.py``) steps PyFlyt and PyBullet. The
default stable-envs backend steps a Numba port of them, which agrees with
PyBullet in free flight and approximates the contacts, so the comparisons
stop before the rocket lands.

The rollouts compare each env with one old env made with its seed. The old
``World`` drew the episode id from the env's random generator after each
reset, which also draws the thrust noise, so its rollouts are not the ones
of PyFlyt.
"""

import importlib
import warnings

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.envs.snv import RECORDS
from stable_worldmodel.policy import RandomPolicy
from stable_worldmodel.world import EnvPool, SnvPool

pytest.importorskip('PyFlyt')

from PIL import Image  # noqa: E402

from .legacy import rocket_landing as legacy  # noqa: E402

ENV_ID = 'swm/PFRocketLanding-v0'
STEPS = 200
# Raw MSE (uint8 scale) of the frames against the old PyBullet frames.
FRAME_MSE = 1.0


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


def _old_rollout(num_envs, actions, seed, options=None, **kwargs):
    """``_rollout`` of one old env per row, made with seed ``seed + i``."""
    envs = [legacy.RocketLandingEnv(**kwargs) for _ in range(num_envs)]
    obs = [
        env.reset(seed=seed + i, options=options)[0]
        for i, env in enumerate(envs)
    ]
    out = [{'observation': np.stack(obs)[:, None]}]
    for action in actions:
        steps = [env.step(a) for env, a in zip(envs, action)]
        out.append(
            {
                'observation': np.stack([s[0] for s in steps])[:, None],
                'reward': np.array([s[1] for s in steps], np.float32),
                'terminated': np.array([s[2] for s in steps]),
                'truncated': np.array([s[3] for s in steps]),
            }
        )
    for env in envs:
        env.close()
    return out


def _assert_close(new, old, rtol=1e-9, atol=1e-9):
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
    assert set(new.infos) == set(old.infos)
    for key in old.infos:
        assert np.shape(new.infos[key]) == np.shape(old.infos[key]), key
        assert new.infos[key].dtype == old.infos[key].dtype, key
    new.close()
    old.close()


@pytest.mark.parametrize(
    'options',
    [None, {'accelerate_drop': False}, {'randomize_drop': True}],
)
def test_free_flight_matches_the_old_env(options):
    pool = SnvPool(ENV_ID, num_envs=2)
    actions = _actions(pool.action_space, STEPS, seed=1)
    _assert_close(
        _rollout(pool, actions, seed=7, options=options),
        _old_rollout(2, actions, 7, options),
    )
    pool.close()


def test_world_rollout_is_the_gym_make_rollout():
    world = swm.World(ENV_ID, num_envs=2, image_shape=(16, 16))
    actions = _actions(world.envs.action_space, 30, seed=4)
    rows = _rollout(world.envs, actions, seed=3)
    for i in range(2):
        env = gym.make(ENV_ID)
        obs, _ = env.reset(seed=3 + i)
        np.testing.assert_array_equal(rows[0]['observation'][i, 0], obs)
        for t, action in enumerate(actions, 1):
            obs, *_ = env.step(action[i])
            np.testing.assert_array_equal(rows[t]['observation'][i, 0], obs)
        env.close()
    world.close()


def test_constructor_arguments_match_the_old_env():
    kwargs = {
        'agent_hz': 20,
        'max_duration_seconds': 3.0,
        'sparse_reward': True,
        'ceiling': 400.0,
    }
    pool = SnvPool(ENV_ID, num_envs=2, **kwargs)
    actions = _actions(pool.action_space, 130, seed=2)
    a = _rollout(pool, actions, seed=0)
    b = _old_rollout(2, actions, 0, **kwargs)

    def first(rollout):
        return next(
            t
            for t, step in enumerate(rollout[1:], 1)
            if step['truncated'].any()
        )

    assert first(a) == first(b)
    _assert_close(a[: first(b) + 1], b[: first(b) + 1])
    pool.close()


def test_start_values_set_the_start():
    """The old env ignored ``variation_values``; stable-envs applies them."""
    values = {
        'environment.start_height_ratio': np.float32(0.8),
        'environment.start_horizontal_offset': np.array(
            [1.0, -0.5], np.float32
        ),
        'environment.start_tilt': np.array([0.1, -0.05], np.float32),
    }
    pool = SnvPool(ENV_ID, num_envs=2)
    _, infos = pool.reset(seed=1, options={'variation_values': values})
    read = pool.variation_values()
    for name, value in values.items():
        np.testing.assert_allclose(read[name], [value] * 2, err_msg=name)
    position = infos['observation'][:, 0, 10:13]
    np.testing.assert_allclose(position[:, :2], [[1.0, -0.5]] * 2, atol=0.01)
    _, default = SnvPool(ENV_ID, num_envs=2).reset(seed=1)
    assert (position[:, 2] < default['observation'][:, 0, 12] - 40).all()
    pool.close()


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
        assert values[name].dtype == leaf.dtype, name
    old.close()
    world.close()


def test_variation_space_keeps_the_swm_leaves():
    pool = SnvPool(ENV_ID, num_envs=1)
    old = legacy.RocketLandingEnv()
    new_space, old_space = pool.variation_space, old.variation_space
    assert isinstance(new_space, swm.spaces.Dict)
    assert sorted(new_space.names()) == sorted(old_space.names())
    for name in old_space.names():
        a = swm.utils.get_in(new_space, name.split('.'))
        b = swm.utils.get_in(old_space, name.split('.'))
        assert isinstance(b, type(a)), name
        np.testing.assert_array_equal(a.low, b.low, err_msg=name)
        np.testing.assert_array_equal(a.high, b.high, err_msg=name)
        assert a.dtype == b.dtype, name
        assert a.shape == b.shape, name
        np.testing.assert_array_equal(
            a.init_value, np.asarray(b.init_value, dtype=b.dtype), name
        )
    pool.close()
    old.close()


def test_partial_reset_starts_the_seeded_episode():
    """The reset row draws from its RenderState (``to_render_state``)."""
    pool = SnvPool(ENV_ID, num_envs=3, image_shape=(32, 32))
    assert callable(getattr(pool.env, 'to_render_state', None))
    _, infos = pool.reset(seed=10)
    before = infos['observation'].copy()
    pixels = infos['pixels'].copy()
    _, infos = pool.reset(seed=[None, 21, None], mask=np.array([0, 1, 0]))
    after = infos['observation'].copy()
    np.testing.assert_array_equal(after[[0, 2]], before[[0, 2]])
    np.testing.assert_array_equal(infos['pixels'][[0, 2]], pixels[[0, 2]])
    fresh = SnvPool(ENV_ID, num_envs=3, image_shape=(32, 32))
    _, fresh_infos = fresh.reset(seed=20)
    np.testing.assert_array_equal(after[1], fresh_infos['observation'][1])
    np.testing.assert_array_equal(infos['pixels'][1], fresh_infos['pixels'][1])
    pool.close()
    fresh.close()


def test_action_column_is_float64():
    pool = SnvPool(ENV_ID, num_envs=2)
    _, infos = pool.reset(seed=0)
    assert infos['action'].dtype == np.float64
    assert pool.single_action_space.dtype == np.float64
    pool.close()


def _mse(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(((a - b) ** 2).mean())


def test_frames_against_the_old_renderer():
    """Raw MSE of the frames of one old env per seed, at 480, 224 and 64."""
    n, steps = 2, 20
    pools = {
        size: SnvPool(ENV_ID, num_envs=n, image_shape=(size, size))
        for size in (224, 64)
    }
    olds = [legacy.RocketLandingEnv(render_mode='rgb_array') for _ in range(n)]
    for i, old in enumerate(olds):
        old.reset(seed=7 + i)
    infos = {size: pool.reset(seed=7)[1] for size, pool in pools.items()}
    actions = _actions(pools[224].action_space, steps, seed=3)
    errors = {480: [], 224: [], 64: []}
    for k in range(steps + 1):
        native = pools[224].env.render().numpy()
        for i, old in enumerate(olds):
            frame = old.render()
            errors[480].append(_mse(native[i], frame))
            for size in (224, 64):
                pil = Image.fromarray(frame).resize(
                    (size, size), Image.BILINEAR
                )
                errors[size].append(_mse(infos[size]['pixels'][i, 0], pil))
        if k < steps:
            for i, old in enumerate(olds):
                old.step(actions[k][i])
            infos = {
                size: pool.step(actions[k])[-1] for size, pool in pools.items()
            }
    mse = {size: float(np.mean(v)) for size, v in errors.items()}
    print(
        f'{ENV_ID} frame MSE: native 480 {mse[480]:.4f}, image_shape 224 '
        f'{mse[224]:.4f}, image_shape 64 {mse[64]:.4f}'
    )
    assert max(mse.values()) < FRAME_MSE
    for old in olds:
        old.close()
    for pool in pools.values():
        pool.close()


def test_dataset_evaluation_is_not_mapped():
    """stable-envs has no reset option for a full rocket start state."""

    class Dataset:
        column_names = ['pixels', 'observation', 'action']

        def load_chunk(self, episodes, start, end):
            import torch

            return [
                {
                    'pixels': torch.zeros(3, 3, 8, 8, dtype=torch.uint8),
                    'observation': np.zeros((3, 30)),
                    'action': np.zeros((3, 7)),
                }
                for _ in episodes
            ]

    world = swm.World(ENV_ID, num_envs=2, image_shape=(8, 8))
    world.set_policy(RandomPolicy(seed=0))
    with pytest.raises(NotImplementedError, match='W8'):
        world.evaluate(
            dataset=Dataset(),
            episodes_idx=[0, 1],
            start_steps=[0, 0],
            goal_offset=2,
            eval_budget=2,
        )
    world.close()


def test_old_import_paths():
    import stable_worldmodel.envs.rocket_landing as package
    from stable_worldmodel.envs.snv import SnvEnv
    from stable_worldmodel.policy import RocketLandingExpert

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        from stable_worldmodel.envs.rocket_landing import (
            expert_policy,
            pyflyt_rocketlanding,
        )
    for module in (expert_policy, pyflyt_rocketlanding):
        with pytest.warns(DeprecationWarning, match='deprecated'):
            importlib.reload(module)
    assert package.ExpertPolicy is RocketLandingExpert
    env = package.RocketLandingEnv(agent_hz=20)
    assert isinstance(env, SnvEnv)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (30,)
    env.close()
