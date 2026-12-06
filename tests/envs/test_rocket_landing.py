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

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.envs.snv import RECORDS
from stable_worldmodel.policy import RandomPolicy
from stable_worldmodel.world import SnvPool
from stable_worldmodel.world.snv_pool import resize_frames

pytest.importorskip('PyFlyt')

from PIL import Image  # noqa: E402

from ._snv import (  # noqa: E402
    FakeDataset,
    actions,
    assert_deprecated_module,
    assert_same,
    assert_same_columns,
    assert_same_info,
    assert_same_rollout,
    gym_lockstep,
    mse,
    old_id,
    old_rollout,
    pair,
    random_step,
    rollout,
)
from .legacy import rocket_landing as legacy  # noqa: E402

ENV_ID = 'swm/PFRocketLanding-v0'
STEPS = 200
CLOSE = {'rtol': 1e-9, 'atol': 1e-9}
# Raw MSE (uint8 scale) of the frames against the old PyBullet frames.
# Measured 0.0000 at 480, 224 and 64.
FRAME_MSE = 1.0


def _old_id():
    return old_id(ENV_ID, legacy.RocketLandingEnv)


def _rollout(pool, acts, **reset):
    return rollout(pool, acts, ('observation',), **reset)


def _old_rollout(acts, seed, options=None, **kwargs):
    """:func:`old_rollout` of two old envs, with float32 rewards."""
    envs = [legacy.RocketLandingEnv(**kwargs) for _ in range(2)]
    out = old_rollout(
        envs, acts, lambda obs, info: {'observation': obs}, seed, options
    )
    for env in envs:
        env.close()
    for step in out[1:]:
        step['reward'] = step['reward'].astype(np.float32)
    return out


def test_record():
    assert ENV_ID in RECORDS
    assert gym.spec(ENV_ID).entry_point.endswith('snv:SnvEnv')


def test_gym_make_matches_the_old_env():
    env = gym.make(ENV_ID)
    old = gym.make(_old_id(), render_mode='rgb_array')
    run = gym_lockstep(env, old, [env.action_space.sample()])
    for t, out, old_out in run:
        if t == 0:
            assert_same(out[0], old_out[0], CLOSE)
            assert_same_info(out[1], old_out[1], values=False)
            assert out[1]['goal'].shape == (480, 480, 3)
            continue
        tolerance = {'rtol': 1e-6, 'atol': 1e-6}
        assert_same(out[0], old_out[0], tolerance)
        assert_same(out[1], old_out[1], tolerance)
        assert_same_info(out[-1], old_out[-1], skip=('goal',))
    assert env.render().shape == old.render().shape
    env.close()
    old.close()


def test_info_columns_match_the_old_env():
    new, old = pair(ENV_ID, _old_id())
    assert_same_columns(random_step(new), random_step(old))
    new.close()
    old.close()


@pytest.mark.parametrize(
    'options',
    [None, {'accelerate_drop': False}, {'randomize_drop': True}],
)
def test_free_flight_matches_the_old_env(options):
    pool = SnvPool(ENV_ID, num_envs=2)
    acts = actions(pool, STEPS, seed=1)
    assert_same_rollout(
        _rollout(pool, acts, seed=7, options=options),
        _old_rollout(acts, 7, options),
        **CLOSE,
    )
    pool.close()


def test_world_rollout_is_the_gym_make_rollout():
    world = swm.World(ENV_ID, num_envs=2, image_shape=(16, 16))
    acts = actions(world.envs, 30, seed=4)
    rows = _rollout(world.envs, acts, seed=3)
    for i in range(2):
        env = gym.make(ENV_ID)
        obs, _ = env.reset(seed=3 + i)
        np.testing.assert_array_equal(rows[0]['observation'][i, 0], obs)
        for t, action in enumerate(acts, 1):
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
    acts = actions(pool, 130, seed=2)
    a = _rollout(pool, acts, seed=0)
    b = _old_rollout(acts, 0, **kwargs)

    def first(rollout):
        return next(
            t
            for t, step in enumerate(rollout[1:], 1)
            if step['truncated'].any()
        )

    assert first(a) == first(b)
    assert_same_rollout(a[: first(b) + 1], b[: first(b) + 1], **CLOSE)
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
    pool = SnvPool(ENV_ID, num_envs=2, image_shape=(64, 64))
    _, infos = pool.reset(seed=0, options={'variation': ['rocket', 'pad']})
    assert pool.env.frame_spec.shape == (480, 480, 3)
    goal = pool.env.render(pool.env.goal_render_state(pool._state))
    goal = resize_frames(goal, (64, 64), pool._resample)
    np.testing.assert_array_equal(infos['goal'][:, 0], goal.numpy())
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
        # The old colour leaves are RGBBox, a Box subclass.
        assert isinstance(b, type(a)), name
        assert a.dtype == b.dtype and a.shape == b.shape, name
        np.testing.assert_array_equal(a.low, b.low, err_msg=name)
        np.testing.assert_array_equal(a.high, b.high, err_msg=name)
        np.testing.assert_array_equal(
            a.init_value, np.asarray(b.init_value, b.dtype), name
        )
    pool.close()
    old.close()


def test_action_column_is_float64():
    pool = SnvPool(ENV_ID, num_envs=2)
    _, infos = pool.reset(seed=0)
    assert infos['action'].dtype == np.float64
    assert pool.single_action_space.dtype == np.float64
    pool.close()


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
    acts = actions(pools[224], steps, seed=3)
    errors = {480: [], 224: [], 64: []}
    for k in range(steps + 1):
        native = pools[224].env.render().numpy()
        for i, old in enumerate(olds):
            frame = old.render()
            errors[480].append(mse(native[i], frame))
            for size in (224, 64):
                pil = Image.fromarray(frame).resize(
                    (size, size), Image.BILINEAR
                )
                errors[size].append(mse(infos[size]['pixels'][i, 0], pil))
        if k < steps:
            for i, old in enumerate(olds):
                old.step(acts[k][i])
            infos = {
                size: pool.step(acts[k])[-1] for size, pool in pools.items()
            }
    assert max(np.mean(v) for v in errors.values()) < FRAME_MSE
    for old in olds:
        old.close()
    for pool in pools.values():
        pool.close()


def test_dataset_evaluation_is_not_mapped():
    """stable-envs has no reset option for a full rocket start state."""
    dataset = FakeDataset(
        lambda e, t: {'observation': np.zeros(30)}, action_shape=(7,)
    )
    world = swm.World(ENV_ID, num_envs=2, image_shape=(8, 8))
    world.set_policy(RandomPolicy(seed=0))
    with pytest.raises(NotImplementedError, match='dataset-driven evaluation'):
        world.evaluate(
            dataset=dataset,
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

    for name in ('expert_policy', 'pyflyt_rocketlanding'):
        assert_deprecated_module(
            f'stable_worldmodel.envs.rocket_landing.{name}'
        )
    assert package.ExpertPolicy is RocketLandingExpert
    env = package.RocketLandingEnv(agent_hz=20)
    assert isinstance(env, SnvEnv)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (30,)
    env.close()
