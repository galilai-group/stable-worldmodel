"""Classic-control ids on stable-envs against the SWM wrappers they replace.

The old wrappers (``legacy/gymnasium_control.py``) step Gymnasium, so they
are the reference for observations, rewards, flags, info columns and frames.
"""

import warnings

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.envs.snv import RECORDS
from stable_worldmodel.policy import RandomPolicy
from stable_worldmodel.world import EnvPool, SnvPool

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
# Values that float32 holds exactly: stable-envs keeps reset values of the
# physics leaves as float32, and the old wrappers kept them as given.
PHYSICS = {
    'swm/CartPoleControl-v1': {
        'physics.gravity': [12.0],
        'physics.length': [0.375],
        'physics.tau': [0.03125],
    },
    'swm/MountainCarControl-v0': {
        'physics.gravity': [0.0029296875],
        'physics.max_speed': [0.09375],
    },
    'swm/MountainCarContinuousControl-v0': {'physics.power': [0.001953125]},
    'swm/AcrobotControl-v1': {
        'physics.link_length_1': [1.25],
        'physics.link_mass_2': [0.75],
    },
    'swm/PendulumControl-v1': {
        'physics.g': [12.5],
        'physics.dt': [0.0390625],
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


def _old_id(env_id):
    old = env_id.replace('swm/', 'swm-test/Old')
    if old not in gym.registry:
        gym.register(id=old, entry_point=OLD[env_id])
    return old


def _u8(value):
    return (np.clip(np.asarray(value), 0, 1) * 255 + 0.5).astype(np.uint8)


def _actions(pool, steps, seed=0):
    space = pool.action_space
    space.seed(seed)
    return [space.sample() for _ in range(steps)]


def _pair(swm_id, num_envs=3, **kwargs):
    new = swm.World(swm_id, num_envs=num_envs, image_shape=(32, 32), **kwargs)
    old = swm.World(
        _old_id(swm_id), num_envs=num_envs, image_shape=(32, 32), **kwargs
    )
    assert isinstance(new.envs, SnvPool) and isinstance(old.envs, EnvPool)
    return new, old


def _rollout(pool, actions, **reset):
    _, infos = pool.reset(**reset)
    out = [{k: np.copy(infos[k]) for k in ('observation', 'state')}]
    for action in actions:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _, reward, terminated, truncated, infos = pool.step(action)
        out.append(
            {
                'observation': np.copy(infos['observation']),
                'state': np.copy(infos['state']),
                'reward': reward.copy(),
                'terminated': terminated.copy(),
                'truncated': truncated.copy(),
            }
        )
    return out


def _assert_same_rollout(new, old):
    assert len(new) == len(old)
    for t, (a, b) in enumerate(zip(new, old)):
        for key in b:
            np.testing.assert_array_equal(a[key], b[key], err_msg=f'{key} {t}')


def test_records():
    assert set(IDS) <= set(RECORDS)
    for env_id in IDS:
        assert gym.spec(env_id).entry_point.endswith('snv:SnvEnv')
    assert swm.envs.DISCRETE_WORLDS >= {
        'swm/CartPoleControl-v1',
        'swm/MountainCarControl-v0',
        'swm/AcrobotControl-v1',
    }


@pytest.mark.parametrize('env_id', IDS)
def test_gym_make_matches_the_old_env(env_id):
    env = gym.make(env_id)
    old = gym.make(_old_id(env_id), render_mode='rgb_array')
    assert env.observation_space == old.observation_space
    assert env.action_space == old.action_space
    obs, info = env.reset(seed=3)
    old_obs, old_info = old.reset(seed=3)
    np.testing.assert_array_equal(obs, old_obs)
    assert set(info) >= set(old_info)
    assert info['env_name'] == old_info['env_name']
    np.testing.assert_array_equal(info['state'], old_info['state'])
    np.testing.assert_array_equal(env.render(), old.render())
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    old_obs, old_reward, old_terminated, old_truncated, _ = old.step(action)
    np.testing.assert_array_equal(obs, old_obs)
    assert reward == old_reward
    assert (terminated, truncated) == (old_terminated, old_truncated)
    np.testing.assert_array_equal(env.render(), old.render())
    env.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_variation_space_keeps_the_swm_leaves(env_id):
    pool = SnvPool(env_id, num_envs=1)
    old = OLD[env_id]()
    new_space, old_space = pool.variation_space, old.variation_space
    assert sorted(new_space.names()) == sorted(old_space.names())
    for name in old_space.names():
        a = swm.utils.get_in(new_space, name.split('.'))
        b = swm.utils.get_in(old_space, name.split('.'))
        np.testing.assert_allclose(a.low, b.low, err_msg=name)
        np.testing.assert_allclose(a.high, b.high, err_msg=name)
        np.testing.assert_allclose(a.value, b.value, err_msg=name)
    pool.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_info_columns_match_the_old_env(env_id):
    new, old = _pair(env_id)
    for world in (new, old):
        world.set_policy(RandomPolicy(seed=0))
        world.envs.reset(seed=0)
        world.infos = world.envs.step(world.policy.get_action(None))[-1]
    old_keys = set(old.infos) - {'render_time'}
    assert set(new.infos) == old_keys
    for key in old_keys:
        if key == 'env_name':
            assert new.infos[key] == old.infos[key]
            continue
        assert np.shape(new.infos[key]) == np.shape(old.infos[key]), key
    for key in ('observation', 'state', 'action'):
        assert new.infos[key].dtype == old.infos[key].dtype, key
    new.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_rollouts_match_the_old_env(env_id):
    new, old = _pair(env_id)
    actions = _actions(new.envs, 120)
    _assert_same_rollout(
        _rollout(new.envs, actions, seed=5),
        _rollout(old.envs, actions, seed=5),
    )
    new.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
def test_physics_values_match_the_old_env(env_id):
    new, old = _pair(env_id)
    options = {'variation_values': PHYSICS[env_id]}
    actions = _actions(new.envs, 80, seed=1)
    _assert_same_rollout(
        _rollout(new.envs, actions, seed=2, options=options),
        _rollout(old.envs, actions, seed=2, options=options),
    )
    values = new.envs.variation_values()
    for name, value in PHYSICS[env_id].items():
        np.testing.assert_allclose(values[name][:, 0], value[0], rtol=1e-6)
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
    new, old = _pair(env_id, max_episode_steps=None, **kwargs)
    actions = _actions(new.envs, 220, seed=4)
    a = _rollout(new.envs, actions, seed=7)
    b = _rollout(old.envs, actions, seed=7)
    _assert_same_rollout(a, b)
    for name, value in kwargs.items():
        if name != 'env_id':
            assert getattr(new.envs.env, name) == value
    if 'env_id' in kwargs:
        assert new.envs.env.max_episode_steps == 200
        assert a[200]['truncated'].all() and not a[199]['truncated'].any()
        assert new.envs._infos['env_name'][0][0] == 'CartPole-v0'
    new.close()
    old.close()


def test_pendulum_g_sets_the_gravity_default():
    pool = SnvPool('swm/PendulumControl-v1', num_envs=2)
    reference = SnvPool('swm/PendulumControl-v1', num_envs=2, g=12.5)
    actions = _actions(pool, 50)
    options = {'variation_values': {'physics.g': [12.5]}}
    _assert_same_rollout(
        _rollout(reference, actions, seed=0),
        _rollout(pool, actions, seed=0, options=options),
    )
    assert reference.variation_space['physics']['g'].value[0] == 12.5
    np.testing.assert_array_equal(reference.state.physics.g.numpy(), 12.5)
    pool.close()
    reference.close()


def test_unsupported_arguments_raise():
    with pytest.raises(ValueError, match='env_id'):
        SnvPool('swm/CartPoleControl-v1', num_envs=1, env_id='CartPole-v9')
    with pytest.raises(ValueError, match='env_id'):
        SnvPool('swm/PendulumControl-v1', num_envs=1, env_id='CartPole-v1')
    with pytest.raises(NotImplementedError, match='rgb_array'):
        SnvPool('swm/AcrobotControl-v1', num_envs=1, render_mode='human')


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


@pytest.mark.parametrize('env_id', IDS)
def test_set_colors_draw_the_swm_colors(env_id):
    pool = SnvPool(env_id, num_envs=2, image_shape=(32, 32))
    old = OLD[env_id](render_mode='rgb_array')
    options = {'variation_values': COLORS[env_id]}
    pool.reset(seed=0, options=options)
    old.reset(seed=0, options=options)
    values = pool.variation_values()
    frame = pool.env.render().numpy()[0]
    old_frame = old.render()
    for name, value in COLORS[env_id].items():
        np.testing.assert_allclose(values[name], [value] * 2, rtol=1e-6)
        assert (old_frame == _u8(value)).all(-1).any(), name
        assert (frame == _u8(value)).all(-1).any(), name
    pool.close()
    old.close()


@pytest.mark.parametrize('env_id', IDS)
@pytest.mark.parametrize('names', [['all'], ['visuals'], ['physics']])
def test_sampled_variation(env_id, names):
    world = swm.World(env_id, num_envs=4, image_shape=(16, 16))
    world.set_policy(RandomPolicy(seed=0))
    world.reset(seed=0, options={'variation': names})
    space = world.envs.variation_space
    values = world.envs.variation_values()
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
            assert (value >= leaf.low - 1e-6).all()
            assert (value <= leaf.high + 1e-6).all()
            assert len(np.unique(value, axis=0)) > 1, name
        else:
            np.testing.assert_allclose(value, [leaf.value] * 4, rtol=1e-6)
    s = world.policy.state
    for name in leaves:
        if name.startswith('physics.'):
            np.testing.assert_allclose(
                s[name].numpy().reshape(4, -1), values[name], rtol=1e-6
            )
    if 'visuals.bg' in leaves:
        corner = world.envs.env.render().numpy()[:, 0, 0]
        np.testing.assert_array_equal(corner, _u8(values['visuals.bg']))
    world.close()


@pytest.mark.parametrize('env_id', IDS)
def test_partial_reset_starts_the_seeded_episode(env_id):
    options = {'variation': ['all']}
    pool = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    _, infos = pool.reset(seed=10, options=options)
    before = {k: np.copy(v) for k, v in infos.items() if k != 'env_name'}
    _, infos = pool.reset(
        seed=[None, 21, None], options=options, mask=np.array([0, 1, 0])
    )
    after = {k: np.copy(v) for k, v in infos.items() if k != 'env_name'}
    fresh = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    _, infos = fresh.reset(seed=20, options=options)
    for key in after:
        if key == 'id':
            continue
        np.testing.assert_array_equal(
            after[key][[0, 2]], before[key][[0, 2]], err_msg=key
        )
        np.testing.assert_array_equal(after[key][1], infos[key][1], key)
    assert pool.seeds.tolist() == [10, 21, 12]
    actions = _actions(pool, 30)
    a = _rollout(pool, actions, seed=[None, None, None], mask=np.zeros(3))
    b = _rollout(fresh, actions, seed=[None, None, None], mask=np.zeros(3))
    for x, y in zip(a[1:], b[1:]):
        np.testing.assert_array_equal(x['observation'][1], y['observation'][1])
    pool.close()
    fresh.close()


@pytest.mark.parametrize('env_id', IDS)
def test_masked_step_holds_the_other_envs(env_id):
    pool = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    pool.reset(seed=0)
    actions = _actions(pool, 2)
    pool.step(actions[0])
    held = {k: np.copy(v) for k, v in pool._infos.items() if k != 'env_name'}
    mask = np.array([True, False, True])
    _, reward, terminated, truncated, infos = pool.step(actions[1], mask=mask)
    assert reward[1] == 0 and not terminated[1] and not truncated[1]
    for key, value in held.items():
        np.testing.assert_array_equal(infos[key][1], value[1], err_msg=key)
    assert infos['step_idx'][:, 0].tolist() == [2, 1, 2]
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_frames_are_resized_to_the_image_shape(env_id):
    pool = SnvPool(env_id, num_envs=2, image_shape=(48, 32))
    _, infos = pool.reset(seed=0)
    assert pool.env.frame_spec.shape[:2] in ((400, 600), (500, 500))
    assert infos['pixels'].shape == (2, 1, 48, 32, 3)
    assert 'goal' not in infos
    pool.close()


def test_collect_round_trip(tmp_path):
    world = swm.World(
        'swm/CartPoleControl-v1',
        num_envs=2,
        image_shape=(32, 32),
        max_episode_steps=5,
    )
    world.set_policy(RandomPolicy(seed=0))
    world.collect(
        tmp_path / 'cartpole.lance', episodes=3, seed=0, progress=False
    )
    world.close()
    ds = swm.data.load_dataset(str(tmp_path / 'cartpole.lance'))
    ep = ds.load_episode(0)
    assert int(ds.lengths[0]) <= 6
    assert tuple(ep['pixels'].shape[1:]) == (3, 32, 32)
    assert tuple(ep['state'].shape[1:]) == (4,)


def test_legacy_path_reads_the_state():
    world = swm.World('swm/CartPoleControl-v1', num_envs=2, image_shape=(8, 8))
    world.reset(seed=0, options={'variation': ['all']})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        env = world.envs.envs[1].unwrapped
    values = world.envs.variation_values()
    np.testing.assert_allclose(env.gravity, values['physics.gravity'][1])
    np.testing.assert_array_equal(
        env.variation_space['visuals']['bg'].value, values['visuals.bg'][1]
    )
    world.close()
