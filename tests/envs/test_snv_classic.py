"""Classic-control ids on stable-envs against the SWM wrappers they replace.

The old wrappers (``legacy/gymnasium_control.py``) step Gymnasium, so they
are the reference for observations, rewards, flags, info columns and frames.
"""

import warnings

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.envs.snv import RECORDS, SnvEnv
from stable_worldmodel.envs.snv.classic import _u8
from stable_worldmodel.policy import RandomPolicy
from stable_worldmodel.world import SnvPool

from ._snv import (
    FakeDataset,
    assert_deprecated_module,
    assert_same_columns,
    assert_same_info,
    assert_same_rollout,
    assert_same_variation_space,
    gym_lockstep,
    mse,
    old_id,
    pair,
    random_step,
    rollout,
)
from ._snv import actions as _actions
from .legacy import gymnasium_control as legacy

OLD = {
    'swm/CartPoleControl-v1': legacy.CartPoleWrapper,
    'swm/MountainCarControl-v0': legacy.MountainCarWrapper,
    'swm/MountainCarContinuousControl-v0': (
        legacy.MountainCarContinuousWrapper
    ),
    'swm/AcrobotControl-v1': legacy.AcrobotWrapper,
    'swm/PendulumControl-v1': legacy.PendulumWrapper,
}
IDS = list(OLD)
STEPS = 200
# State fields that make the Gymnasium ``state`` attribute, in order.
FIELDS = {
    'swm/CartPoleControl-v1': ('x', 'x_dot', 'theta', 'theta_dot'),
    'swm/MountainCarControl-v0': ('position', 'velocity'),
    'swm/MountainCarContinuousControl-v0': ('position', 'velocity'),
    'swm/AcrobotControl-v1': ('theta1', 'theta2', 'dtheta1', 'dtheta2'),
    'swm/PendulumControl-v1': ('theta', 'theta_dot'),
}
# Values that float32 does not hold: the trajectory follows the float64
# value, as in the old wrappers.
PHYSICS = {
    'swm/CartPoleControl-v1': {
        'physics.gravity': [9.81],
        'physics.length': [0.45],
        'physics.tau': [0.025],
    },
    'swm/MountainCarControl-v0': {
        'physics.gravity': [0.0031],
        'physics.force': [0.0012],
    },
    'swm/MountainCarContinuousControl-v0': {'physics.power': [0.0017]},
    'swm/AcrobotControl-v1': {
        'physics.link_length_1': [1.1],
        'physics.link_mass_2': [0.9],
        'physics.link_moi': [1.3],
    },
    'swm/PendulumControl-v1': {
        'physics.g': [9.81],
        'physics.dt': [0.04],
        'physics.m': [1.1],
    },
}
COLORS = {
    'swm/CartPoleControl-v1': {
        'visuals.bg': [0.7, 0.8, 0.9],
        'visuals.cart': [0.3, 0.1, 0.2],
        'visuals.pole': [0.1, 0.9, 0.4],
    },
    'swm/MountainCarControl-v0': {'visuals.fg': [0.3, 0.1, 0.2]},
    'swm/MountainCarContinuousControl-v0': {'visuals.bg': [0.7, 0.8, 0.9]},
    'swm/AcrobotControl-v1': {
        'visuals.link': [0.9, 0.1, 0.1],
        'visuals.line': [0.2, 0.3, 0.1],
    },
    'swm/PendulumControl-v1': {
        'visuals.rod': [0.1, 0.2, 0.9],
        'visuals.hub': [0.3, 0.1, 0.2],
    },
}
# A start state (as the ``state`` column) one step before an event: a
# termination, or the Pendulum speed limit.
NEAR_EVENT = {
    'swm/CartPoleControl-v1': [0.0, 0.0, 0.205, 1.0],
    'swm/MountainCarControl-v0': [0.49, 0.03],
    'swm/MountainCarContinuousControl-v0': [0.49, 0.03],
    'swm/AcrobotControl-v1': [np.cos(2.2), np.sin(2.2), 1.0, 0.0, 0.0, 0.0],
    'swm/PendulumControl-v1': [np.cos(0.5), np.sin(0.5), 7.99],
}
# Raw MSE bounds (uint8 scale) of frames with set colours: the old
# wrappers swapped exact pixel colours after Gymnasium drew the frame,
# stable-envs draws the scene with the colours. Measured at most 7.28
# (native, Pendulum) and 1.24 (64x64, Pendulum).
COLOR_MSE = {'native': 12.0, 'small': 3.0}


def _old_id(env_id):
    return old_id(env_id, OLD[env_id])


def _pair(env_id, num_envs=3, **kwargs):
    return pair(env_id, _old_id(env_id), num_envs=num_envs, **kwargs)


def _rollout(pool, actions, **reset):
    return rollout(pool, actions, ('observation', 'state'), **reset)


def _sync(env_id, old, pool, i):
    """Write the State of env ``i`` into the Gymnasium env of ``old``."""
    env = old.env.unwrapped
    values = [float(pool.state[n][i].reshape(-1)[0]) for n in FIELDS[env_id]]
    dtype = np.float64
    # Gymnasium keeps a MountainCarContinuous state as float32 after a step.
    if env_id == 'swm/MountainCarContinuousControl-v0':
        dtype = np.asarray(env.state).dtype
    env.state = np.asarray(values, dtype=dtype)


def _policy(env_id, obs, rng):
    """Actions that reach the events of each id."""
    n = len(obs)
    if env_id == 'swm/CartPoleControl-v1':
        return rng.integers(0, 2, n)
    if env_id == 'swm/MountainCarControl-v0':
        return np.where(obs[:, 1] >= 0, 2, 0)
    if env_id == 'swm/MountainCarContinuousControl-v0':
        return np.where(obs[:, 1] >= 0, 1.0, -1.0)[:, None].astype(np.float32)
    if env_id == 'swm/AcrobotControl-v1':
        return np.where(obs[:, 4] >= 0, 2, 0)
    return np.where(obs[:, 2] >= 0, 2.0, -2.0)[:, None].astype(np.float32)


def test_records():
    assert set(IDS) <= set(RECORDS)
    for env_id in IDS:
        assert gym.spec(env_id).entry_point.endswith('snv:SnvEnv')
    assert swm.envs.DISCRETE_WORLDS >= {
        'swm/CartPoleControl-v1',
        'swm/MountainCarControl-v0',
        'swm/AcrobotControl-v1',
    }


@pytest.mark.parametrize('physics', [False, True])
@pytest.mark.parametrize('env_id', IDS)
def test_same_state_rollout_matches_the_old_env(env_id, physics):
    """Each step starts the old env at the new State."""
    n = 4
    options = {'variation_values': PHYSICS[env_id]} if physics else {}
    pool = SnvPool(env_id, num_envs=n)
    olds = [OLD[env_id]() for _ in range(n)]
    _, infos = pool.reset(seed=0, options=options)
    start = infos['state'][:, 0].astype(np.float64)
    start[0] = NEAR_EVENT[env_id]
    _, infos = pool.reset(seed=0, options={**options, 'state': start})
    for i, old in enumerate(olds):
        old.reset(seed=i, options=options)
    if physics:
        for name, value in PHYSICS[env_id].items():
            assert pool.state[name][0].item() == value[0], name
            env, leaf = olds[0].env.unwrapped, name.split('.', 1)[1]
            got = getattr(env, leaf, None)
            got = getattr(env, leaf.upper()) if got is None else got
            assert got == value[0], name
    rng = np.random.default_rng(0)
    terminations = speed_limits = 0
    seed = 100
    for t in range(STEPS):
        for i, old in enumerate(olds):
            _sync(env_id, old, pool, i)
        actions = _policy(env_id, infos['observation'][:, 0], rng)
        _, _, terminated, truncated, infos = pool.step(actions)
        for i, old in enumerate(olds):
            obs, reward, term, trunc, info = old.step(actions[i])
            where = f'{env_id} t={t} env {i}'
            np.testing.assert_array_equal(
                infos['observation'][i, 0], obs, err_msg=where
            )
            np.testing.assert_array_equal(
                infos['state'][i, 0], info['state'], err_msg=where
            )
            assert infos['reward'][i, 0] == reward, where
            assert (terminated[i], truncated[i]) == (term, trunc), where
        terminations += int(terminated.sum())
        if env_id == 'swm/PendulumControl-v1':
            speed = pool.state.theta_dot.reshape(-1).abs()
            speed_limits += int((speed == 8.0).sum())
        done = terminated | truncated
        if done.any():
            seeds = [seed + i if d else None for i, d in enumerate(done)]
            _, infos = pool.reset(seed=seeds, options=options, mask=done)
            for i in np.flatnonzero(done):
                olds[i].reset(seed=seeds[i], options=options)
            seed += n
    if env_id == 'swm/PendulumControl-v1':
        assert speed_limits > 0
    else:
        assert terminations > 0
    pool.close()
    for old in olds:
        old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_physics_values_keep_their_float64_value(env_id):
    """Physics values that float32 does not hold give the old trajectory."""
    new, old = _pair(env_id)
    options = {'variation_values': PHYSICS[env_id]}
    actions = _actions(new.envs, STEPS, seed=1)
    assert_same_rollout(
        _rollout(new.envs, actions, seed=2, options=options),
        _rollout(old.envs, actions, seed=2, options=options),
    )
    values = new.envs.variation_values()
    for name, value in PHYSICS[env_id].items():
        assert values[name].dtype == np.float32
        np.testing.assert_array_equal(values[name][:, 0], np.float32(value[0]))
        state = new.envs.state[name].reshape(-1).numpy()
        np.testing.assert_array_equal(state, value[0])
    new.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_gym_make_matches_the_old_env(env_id):
    env = gym.make(env_id)
    old = gym.make(_old_id(env_id), render_mode='rgb_array')
    for _, out, old_out in gym_lockstep(env, old, [env.action_space.sample()]):
        for a, b in zip(out[:-1], old_out[:-1], strict=True):
            np.testing.assert_array_equal(a, b)
        assert_same_info(out[-1], old_out[-1])
        np.testing.assert_array_equal(env.render(), old.render())
    env.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_variation_space_keeps_the_swm_leaves(env_id):
    pool = SnvPool(env_id, num_envs=1)
    old = OLD[env_id]()
    assert_same_variation_space(
        pool.variation_space, old.variation_space, value='value'
    )
    pool.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_info_columns_match_the_old_env(env_id):
    new, old = _pair(env_id)
    assert_same_columns(
        random_step(new),
        random_step(old),
        dtype_keys=('observation', 'state', 'action', 'reward'),
    )
    new.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_rollouts_match_the_old_env(env_id):
    new, old = _pair(env_id)
    actions = _actions(new.envs, STEPS)
    assert_same_rollout(
        _rollout(new.envs, actions, seed=5),
        _rollout(old.envs, actions, seed=5),
    )
    new.close()
    old.close()


@pytest.mark.parametrize(
    ('env_id', 'kwargs'),
    [
        ('swm/CartPoleControl-v1', {'sutton_barto_reward': True}),
        ('swm/MountainCarControl-v0', {'goal_velocity': 0.01}),
        ('swm/MountainCarContinuousControl-v0', {'goal_velocity': 0.01}),
        ('swm/CartPoleControl-v1', {'env_id': 'CartPole-v0'}),
    ],
)
def test_gymnasium_arguments_match_the_old_env(env_id, kwargs):
    # Not ``pair``: its own ``env_id`` argument takes the ``env_id`` kwarg.
    new, old = (
        swm.World(
            i,
            num_envs=3,
            image_shape=(32, 32),
            max_episode_steps=None,
            **kwargs,
        )
        for i in (env_id, _old_id(env_id))
    )
    actions = _actions(new.envs, 220, seed=4)
    a = _rollout(new.envs, actions, seed=7)
    b = _rollout(old.envs, actions, seed=7)
    assert_same_rollout(a, b)
    for name, value in kwargs.items():
        if name != 'env_id':
            assert getattr(new.envs.env, name) == value
    if 'env_id' in kwargs:
        assert new.envs.env.max_episode_steps == 200
        assert a[200]['truncated'].all() and not a[199]['truncated'].any()
        assert new.envs._infos['env_name'][0][0] == 'CartPole-v0'
    new.close()
    old.close()


@pytest.mark.parametrize(
    ('env_id', 'low', 'high'),
    [
        ('swm/CartPoleControl-v1', -0.02, 0.03),
        ('swm/MountainCarControl-v0', -0.55, -0.45),
        ('swm/MountainCarContinuousControl-v0', -0.55, -0.45),
        ('swm/AcrobotControl-v1', -0.05, 0.08),
    ],
)
def test_reset_bounds_match_the_old_env(env_id, low, high):
    new, old = _pair(env_id)
    options = {'low': low, 'high': high}
    actions = _actions(new.envs, 20, seed=3)
    assert_same_rollout(
        _rollout(new.envs, actions, seed=9, options=options),
        _rollout(old.envs, actions, seed=9, options=options),
    )
    new.close()
    old.close()


@pytest.mark.parametrize(
    'options', [{'x_init': 0.5, 'y_init': 0.25}, {'x_init': 2.0}]
)
def test_pendulum_reset_bounds_match_the_old_env(options):
    new, old = _pair('swm/PendulumControl-v1')
    actions = _actions(new.envs, 50, seed=3)
    a = _rollout(new.envs, actions, seed=9, options=options)
    assert_same_rollout(
        a, _rollout(old.envs, actions, seed=9, options=options)
    )
    cos, sin = a[0]['state'][:, 0, 0], a[0]['state'][:, 0, 1]
    assert np.abs(np.arctan2(sin, cos)).max() <= options['x_init'] + 1e-6
    new.close()
    old.close()


def test_reset_bounds_that_differ_between_envs_raise():
    pool = SnvPool('swm/PendulumControl-v1', num_envs=2)
    options = [{'x_init': 0.5}, {'x_init': 1.0}]
    with pytest.raises(NotImplementedError, match='x_init'):
        pool.reset(seed=0, options=options)
    pool.reset(seed=0, options=[{'x_init': 0.5}, {'x_init': 0.5}])
    pool.close()


def test_pendulum_g_sets_the_gravity_default():
    pool = SnvPool('swm/PendulumControl-v1', num_envs=2)
    reference = SnvPool('swm/PendulumControl-v1', num_envs=2, g=9.81)
    actions = _actions(pool, 50)
    options = {'variation_values': {'physics.g': [9.81]}}
    assert_same_rollout(
        _rollout(reference, actions, seed=0),
        _rollout(pool, actions, seed=0, options=options),
    )
    assert reference.variation_space['physics']['g'].value[0] == np.float32(
        9.81
    )
    np.testing.assert_array_equal(reference.state.physics.g.numpy(), 9.81)
    pool.close()
    reference.close()


def test_unsupported_arguments_raise():
    with pytest.raises(ValueError, match='env_id'):
        SnvPool('swm/CartPoleControl-v1', num_envs=1, env_id='CartPole-v9')
    with pytest.raises(ValueError, match='env_id'):
        SnvPool('swm/PendulumControl-v1', num_envs=1, env_id='CartPole-v1')
    with pytest.raises(NotImplementedError, match='rgb_array'):
        SnvPool('swm/AcrobotControl-v1', num_envs=1, render_mode='human')
    pool = SnvPool('swm/CartPoleControl-v1', num_envs=1)
    with pytest.raises(ValueError, match='nope'):
        pool.reset(options={'variation': ['nope']})
    with pytest.raises(ValueError, match='out of'):
        pool.reset(options={'variation_values': {'physics.tau': [1.0]}})
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_native_frames_match_the_old_env(env_id):
    new, old = _pair(env_id, num_envs=2)
    for options in (None, {'variation_values': PHYSICS[env_id]}):
        new.envs.reset(seed=1, options=options)
        old.envs.reset(seed=1, options=options)
        actions = _actions(new.envs, 5)
        for action in [None, *actions]:
            if action is not None:
                new.envs.step(action)
                old.envs.step(action)
            frames = new.envs.env.render().numpy()
            for i in range(2):
                np.testing.assert_array_equal(
                    frames[i], old.envs.envs[i].render()
                )
    new.close()
    old.close()


def _interior(mask):
    """Pixels of ``mask`` whose four neighbours are also in ``mask``."""
    inner = mask.copy()
    inner[1:] &= mask[:-1]
    inner[:-1] &= mask[1:]
    inner[:, 1:] &= mask[:, :-1]
    inner[:, :-1] &= mask[:, 1:]
    return inner


@pytest.mark.parametrize('env_id', IDS)
def test_set_colors_against_the_old_frames(env_id):
    """Interior pixels of each set colour match; the edges differ, so the
    raw MSE is bounded."""
    new = swm.World(env_id, num_envs=2, image_shape=(64, 64))
    old = swm.World(_old_id(env_id), num_envs=2, image_shape=(64, 64))
    options = {'variation_values': COLORS[env_id]}
    _, new_infos = new.envs.reset(seed=0, options=options)
    _, old_infos = old.envs.reset(seed=0, options=options)
    values = new.envs.variation_values()
    for name, value in COLORS[env_id].items():
        np.testing.assert_array_equal(values[name], np.float32([value] * 2))
    native, small = [], []
    frames = new.envs.env.render().numpy()
    for name, value in COLORS[env_id].items():
        assert (frames == _u8(value)).all(-1).any(), name
        assert (old.envs.envs[0].render() == _u8(value)).all(-1).any(), name
    for action in [None, *_actions(new.envs, 30)]:
        if action is not None:
            new_infos = new.envs.step(action)[-1]
            old_infos = old.envs.step(action)[-1]
        frames = new.envs.env.render().numpy()
        for i in range(2):
            old_frame = old.envs.envs[i].render()
            for name, value in COLORS[env_id].items():
                interior = _interior((old_frame == _u8(value)).all(-1))
                np.testing.assert_array_equal(
                    frames[i][interior], old_frame[interior], err_msg=name
                )
            native.append(mse(frames[i], old_frame))
        small.append(
            mse(
                np.asarray(new_infos['pixels'])[:, 0],
                np.asarray(old_infos['pixels'])[:, 0],
            )
        )
    native, small = float(np.mean(native)), float(np.mean(small))
    assert native < COLOR_MSE['native'] and small < COLOR_MSE['small']
    new.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
@pytest.mark.parametrize('names', [['all'], ['visuals'], ['physics']])
def test_sampled_variation(env_id, names):
    world = swm.World(env_id, num_envs=4, image_shape=(16, 16))
    world.set_policy(RandomPolicy(seed=0))
    world.reset(seed=0, options={'variation': names})
    space = world.envs.variation_space
    values = {k: v.copy() for k, v in world.envs.variation_values().items()}
    leaves = [
        n
        for n in space.names()
        if names == ['all'] or n.split('.')[0] in names
    ]
    assert {k[len('variation.') :] for k in world.infos} >= set(leaves)
    for name in space.names():
        leaf = swm.utils.get_in(space, name.split('.'))
        value = values[name]
        if name in leaves:
            np.testing.assert_array_equal(
                world.infos[f'variation.{name}'][:, 0], value
            )
            assert (value >= leaf.low).all() and (value <= leaf.high).all()
            assert len(np.unique(value, axis=0)) > 1, name
        else:
            np.testing.assert_array_equal(value, [leaf.value] * 4)
    s = world.policy.state
    for name in leaves:
        if name.startswith('physics.'):
            np.testing.assert_array_equal(
                s[name].numpy().reshape(4, -1).astype(np.float32),
                values[name],
            )
    if 'visuals.bg' in leaves:
        corner = world.envs.env.render().numpy()[:, 0, 0]
        np.testing.assert_array_equal(corner, _u8(values['visuals.bg']))
    for _ in range(5):
        world.envs.step(world.policy.get_action(None))
    for name in leaves:
        np.testing.assert_array_equal(
            world.envs._infos[f'variation.{name}'][:, 0], values[name]
        )
    world.close()


@pytest.mark.parametrize('env_id', IDS)
def test_sampled_physics_drive_the_old_trajectory(env_id):
    """Sampled physics values give the old trajectory with those values."""
    pool = SnvPool(env_id, num_envs=2)
    pool.reset(seed=3, options={'variation': ['physics']})
    values = pool.variation_values()
    olds = []
    for i in range(2):
        old = OLD[env_id]()
        given = {
            name: [float(pool.state[name][i].reshape(-1)[0])]
            for name in values
            if name.startswith('physics.')
        }
        old.reset(seed=3 + i, options={'variation_values': given})
        olds.append(old)
    actions = _actions(pool, 50)
    for t, action in enumerate(actions):
        for i, old in enumerate(olds):
            _sync(env_id, old, pool, i)
        _, _, _, _, infos = pool.step(action)
        for i, old in enumerate(olds):
            obs, reward, *_ = old.step(action[i])
            np.testing.assert_array_equal(
                infos['observation'][i, 0], obs, err_msg=f't={t}'
            )
            assert infos['reward'][i, 0] == reward
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_state_option_per_env(env_id):
    """The old env started at the ``state`` option gives the same steps."""
    n = 3
    pool = SnvPool(env_id, num_envs=n)
    _, infos = pool.reset(seed=1)
    states = infos['state'][:, 0].astype(np.float64)
    states[1] = NEAR_EVENT[env_id]
    _, infos = pool.reset(
        seed=2, options=[{'state': states[i]} for i in range(n)]
    )
    np.testing.assert_allclose(infos['state'][:, 0], states, atol=1e-6)
    np.testing.assert_allclose(infos['observation'][:, 0], states, atol=1e-6)
    olds = [OLD[env_id]() for _ in range(n)]
    for i, old in enumerate(olds):
        old.reset(seed=i)
        _sync(env_id, old, pool, i)
    for action in _actions(pool, 10):
        _, _, terminated, _, infos = pool.step(action)
        for i, old in enumerate(olds):
            obs, reward, term, *_ = old.step(action[i])
            np.testing.assert_array_equal(infos['observation'][i, 0], obs)
            assert infos['reward'][i, 0] == reward
            assert terminated[i] == term
        if terminated.any():
            break
    pool.close()


def test_partial_state_option_keeps_the_other_envs():
    pool = SnvPool('swm/CartPoleControl-v1', num_envs=3)
    _, infos = pool.reset(seed=0)
    before = infos['state'][:, 0].copy()
    _, infos = pool.reset(
        options={'state': [0.1, 0.2, 0.03, 0.4]}, mask=[0, 1, 0]
    )
    np.testing.assert_array_equal(infos['state'][[0, 2], 0], before[[0, 2]])
    np.testing.assert_array_equal(
        infos['state'][1, 0], np.float32([0.1, 0.2, 0.03, 0.4])
    )
    pool.close()


def _dataset_state(env_id, episode, t):
    """The ``state`` column at step ``t`` of ``episode``."""
    a, b = 0.3 * episode + 0.05 * t, 0.2 - 0.1 * episode
    if env_id == 'swm/PendulumControl-v1':
        state = [np.cos(a), np.sin(a), 0.1 * t]
    elif env_id == 'swm/AcrobotControl-v1':
        state = [np.cos(a), np.sin(a), np.cos(b), np.sin(b), 0.1, -0.1]
    else:
        near = np.asarray(NEAR_EVENT[env_id])
        state = near * (0.5 + 0.1 * episode) + 0.01 * t
    return np.asarray(state, np.float32)


@pytest.mark.parametrize('env_id', IDS)
def test_dataset_evaluation_with_several_envs(env_id):
    """Each env starts at its row's ``state``; ``variation.*`` stays default."""
    n = 3
    variation = {
        name: value
        for name, value in [
            *PHYSICS[env_id].items(),
            *COLORS[env_id].items(),
        ][:2]
    }
    columns = {
        f'variation.{k}': np.asarray(v, np.float32)
        for k, v in variation.items()
    }
    dataset = FakeDataset(
        lambda e, t: {'state': _dataset_state(env_id, e, t), **columns},
        action_shape=(1,),
    )
    world = swm.World(
        env_id, num_envs=n, image_shape=(16, 16), max_episode_steps=4
    )
    world.set_policy(RandomPolicy(seed=0))
    seen = {}
    reset = world.reset

    def spy(seed=None, options=None):
        reset(seed=seed, options=options)
        seen['state'] = world.infos['state'][:, 0].copy()
        seen['values'] = {
            k: v.copy() for k, v in world.envs.variation_values().items()
        }

    world.reset = spy
    episodes, starts = [2, 0, 1], [0, 1, 0]
    results = world.evaluate(
        dataset=dataset,
        episodes_idx=episodes,
        start_steps=starts,
        goal_offset=2,
        eval_budget=2,
    )
    init = np.stack(
        [_dataset_state(env_id, e, t) for e, t in zip(episodes, starts)]
    )
    np.testing.assert_allclose(seen['state'], init, atol=1e-6)
    space = world.envs.variation_space
    for name in variation:
        leaf = swm.utils.get_in(space, name.split('.'))
        np.testing.assert_array_equal(seen['values'][name], [leaf.value] * n)
    assert results['episode_successes'].shape == (n,)
    world.close()


@pytest.mark.parametrize('env_id', IDS)
def test_frames_are_resized_to_the_image_shape(env_id):
    pool = SnvPool(env_id, num_envs=2, image_shape=(48, 32))
    _, infos = pool.reset(seed=0)
    assert pool.env.frame_spec.shape[:2] in ((400, 600), (500, 500))
    assert infos['pixels'].shape == (2, 1, 48, 32, 3)
    assert 'goal' not in infos
    pool.close()


def test_legacy_path_reads_the_state():
    world = swm.World('swm/CartPoleControl-v1', num_envs=2, image_shape=(8, 8))
    world.reset(seed=0, options={'variation': ['all']})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        env = world.envs.envs[1].unwrapped
    values = world.envs.variation_values()
    np.testing.assert_array_equal(
        np.float32(env.gravity), values['physics.gravity'][1]
    )
    np.testing.assert_array_equal(
        env.variation_space['visuals']['bg'].value, values['visuals.bg'][1]
    )
    world.close()


def test_old_import_paths():
    for module, name in [
        ('base', 'GymControlWrapper'),
        ('cartpole', 'CartPoleWrapper'),
        ('mountain_car', 'MountainCarWrapper'),
        ('acrobot', 'AcrobotWrapper'),
        ('pendulum', 'PendulumWrapper'),
    ]:
        loaded = assert_deprecated_module(
            f'stable_worldmodel.envs.gymnasium_control.{module}'
        )
        assert callable(getattr(loaded, name))
    from stable_worldmodel.envs import gymnasium_control

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        wrapper = gymnasium_control.CartPoleWrapper
    for args, kwargs in [
        (('CartPole-v0',), {}),
        ((), {'env_id': 'CartPole-v0'}),
    ]:
        with pytest.warns(DeprecationWarning, match='CartPoleWrapper'):
            env = wrapper(*args, **kwargs)
        assert isinstance(env, SnvEnv)
        obs, info = env.reset(seed=0)
        assert info['env_name'] == 'CartPole-v0' and obs.shape == (4,)
        env.close()
    with pytest.raises(TypeError, match='positional'):
        wrapper('CartPole-v1', 'rgb_array', None)
