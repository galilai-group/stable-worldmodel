"""swm/PushT-Discrete-v1 on stable-envs against the old SWM env.

The same-state tests start the old env in the state of the new env, write
the new state into the old env before each step, and step both with the
same polar bins, so each step compares one transition from the same state.
"""

import importlib
import warnings

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.envs.pusht.env import PushT as OldPushT
from stable_worldmodel.envs.quantizer import PolarQuantizer
from stable_worldmodel.policy import PushTWeakPolicy, RandomPolicy
from stable_worldmodel.world import EnvPool, SnvPool

from .legacy.pusht_discrete import PushTDiscrete
from .test_snv_pusht_tworoom import (
    FRAME_MSE,
    TOLERANCE,
    _Dataset,
    _mse,
    _old_values,
    _pusht_rows,
    _pusht_sync,
    _step_errors,
)

ID = 'swm/PushT-Discrete-v1'
N = 4
# stable-envs casts the dequantized offset to float32; the old env kept it
# in float64. Old steps that take the float32 offset of stable-envs agree
# to TOLERANCE.
DISCRETE_TOLERANCE = 1e-3


def _old_id():
    old = 'swm-test/OldPushT-Discrete-v1'
    if old not in gym.registry:
        gym.register(id=old, entry_point=PushTDiscrete)
    return old


def _olds(pool, infos, **kwargs):
    """One old env per env of ``pool``, in the state of that env."""
    olds = []
    for i in range(pool.num_envs):
        old = PushTDiscrete(**kwargs)
        old.reset(
            seed=0,
            options={
                'variation': [],
                'variation_values': _old_values(
                    old.variation_space, pool.variation_values(), i
                ),
                'state': infos['state'][i, 0],
                'goal_state': infos['goal_state'][i, 0],
            },
        )
        olds.append(old)
    return olds


def _old_step(old, action, float32):
    """Step the old env; with ``float32``, with the float32 offset that
    stable-envs computes from the bins (float64 torch trigonometry)."""
    if not float32:
        return old.step(action)
    import torch

    polar = (
        torch.as_tensor(np.asarray(action), dtype=torch.float64) + 0.5
    ) / 16
    theta = polar[1] * (2 * np.pi)
    offset = torch.stack((polar[0] * theta.cos(), polar[0] * theta.sin()))
    return OldPushT.step(old, offset.to(torch.float32).numpy())


def _rollout(pool, actions, steps, seed, float32=False, **kwargs):
    """Step ``pool`` and one old env per env from the same states.

    ``actions(infos)`` gives the bins of a step. With ``float32``, the old
    env steps with the float32 offset of the bins. Returns the largest error
    of each compared value, the number of steps with a block contact and
    the number of terminations. A row with a contact at reset keeps the
    Pymunk solver cache of the old env's own reset, so its first step is
    not compared numerically.
    """
    _, infos = pool.reset(seed=seed)
    olds = _olds(pool, infos, **kwargs)
    worst = {'reward': 0.0}
    contacts = terminations = 0
    first = infos['n_contacts'][:, 0] > 0
    for k in range(steps):
        for i, old in enumerate(olds):
            _pusht_sync(old, pool, i)
        action = actions(infos)
        _, _, terminated, _, infos = pool.step(action)
        for i, old in enumerate(olds):
            obs, old_reward, old_terminated, _, info = _old_step(
                old, action[i], float32
            )
            if not (k == 0 and first[i]):
                errors = _step_errors(ID, infos, i, obs, info)
                errors['reward'] = abs(infos['reward'][i, 0] - old_reward)
                for name, v in errors.items():
                    worst[name] = max(worst.get(name, 0.0), float(v))
            assert bool(terminated[i]) == bool(old_terminated)
            assert infos['n_contacts'][i, 0] == info['n_contacts']
            terminations += bool(old_terminated)
            contacts += info['n_contacts'] > 0
    for old in olds:
        old.close()
    return worst, contacts, terminations


def _expert(pool, seed):
    policy = PushTWeakPolicy(dist_constraint=50, seed=seed)
    policy.set_env(pool)
    return policy.get_action


def test_record():
    assert gym.spec(ID).entry_point.endswith('snv:SnvEnv')
    assert ID in swm.envs.DISCRETE_WORLDS


@pytest.mark.parametrize('float32', [False, True], ids=['old', 'float32'])
def test_same_state_rollout_matches_the_old_env(float32):
    pool = SnvPool(ID, num_envs=N)
    worst, contacts, terminations = _rollout(
        pool, _expert(pool, 0), 200, 3, float32=float32
    )
    print(
        f'{ID} float32={float32} worst step error: {worst}, contact steps: '
        f'{contacts}, terminations: {terminations}'
    )
    assert contacts > 0
    bound = TOLERANCE['swm/PushT-v1'] if float32 else DISCRETE_TOLERANCE
    assert max(worst.values()) < bound, worst
    pool.close()


@pytest.mark.parametrize(
    'kwargs',
    [
        {'block_cog': (5.0, -10.0)},
        {'damping': 0},
        {'damping': 0.5},
        {'relative': False},
    ],
    ids=['block_cog', 'damping_0', 'damping', 'absolute'],
)
def test_pusht_settings_match_the_old_env(kwargs):
    pool = SnvPool(ID, num_envs=2, **kwargs)
    absolute = kwargs.get('relative') is False
    if absolute:
        rng = np.random.default_rng(1)

        def actions(infos):
            return rng.integers(0, 16, (2, 2))

    else:
        actions = _expert(pool, 1)
    worst, contacts, _ = _rollout(
        pool, actions, 100, 7, float32=True, **kwargs
    )
    print(f'{ID} {kwargs} worst step error: {worst}, contacts: {contacts}')
    # An absolute target is the dequantized offset, near the corner, so the
    # agent does not reach the block.
    assert absolute or contacts > 0
    assert max(worst.values()) < TOLERANCE['swm/PushT-v1'], worst
    pool.close()


def test_frames_against_the_old_renderer():
    pool = SnvPool(ID, num_envs=N)
    act = _expert(pool, 1)
    _, infos = pool.reset(seed=5)
    olds = _olds(pool, infos)
    errors = []
    for _ in range(12):
        for i, old in enumerate(olds):
            _pusht_sync(old, pool, i)
        action = act(infos)
        _, _, _, _, infos = pool.step(action)
        new = pool.env.render().numpy()
        for i, old in enumerate(olds):
            old.step(action[i])
            errors.append(_mse(new[i], old.render()))
    mse = float(np.mean(errors))
    print(f'{ID} frame MSE at 224: {mse:.4f}')
    assert mse < FRAME_MSE['swm/PushT-v1']
    pool.close()


def test_spaces_match_the_old_env():
    env = gym.make(ID)
    old = gym.make(_old_id())
    assert env.action_space == old.action_space
    assert env.action_space == gym.spaces.MultiDiscrete([16, 16])
    assert env.observation_space == old.observation_space
    env.close()
    old.close()


def test_gym_make_render_shape():
    for kwargs, size in (({}, 224), ({'resolution': 96}, 96)):
        env = gym.make(ID, **kwargs)
        env.reset(seed=0)
        assert env.render().shape == (size, size, 3)
        env.close()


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
    assert set(new.infos) == set(old.infos)
    for key in old.infos:
        if key == 'env_name':
            assert new.infos[key] == old.infos[key]
            continue
        assert np.shape(new.infos[key]) == np.shape(old.infos[key]), key
        assert np.asarray(new.infos[key]).dtype == (
            np.asarray(old.infos[key]).dtype
        ), key
    new.close()
    old.close()


@pytest.mark.parametrize('options', [None, {'variation': ['all']}])
def test_gym_make_info_matches_the_old_env(options):
    infos = {}
    for name in (ID, _old_id()):
        env = gym.make(name)
        _, reset_info = env.reset(seed=0, options=options)
        infos[name] = reset_info, env.step(np.array([3, 5]))[-1]
        env.close()
    for new, old in zip(infos[ID], infos[_old_id()], strict=True):
        assert set(new) == set(old)
        for key, value in old.items():
            assert type(new[key]) is type(value), key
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
        render_action=False,
        with_target=True,
        init_value=None,
    )
    pool.reset(seed=0)
    pool.close()


@pytest.mark.parametrize(
    'quantizer',
    [
        PolarQuantizer(8, 8, max_action_distance=1.0),
        PolarQuantizer(16, 16, max_action_distance=2.0),
    ],
)
def test_other_quantizers_raise(quantizer):
    with pytest.raises(NotImplementedError, match='fixed polar bins'):
        SnvPool(ID, num_envs=1, quantizer=quantizer)


def test_init_value_sets_the_default_variation():
    color = np.array([10, 200, 30], dtype=np.uint8)
    pool = SnvPool(ID, num_envs=2, init_value={'background.color': color})
    pool.reset(seed=0)
    old = PushTDiscrete(init_value={'background.color': color})
    old.reset(seed=0)
    for row in pool.variation_values()['background.color']:
        np.testing.assert_array_equal(
            row, old.variation_space['background']['color'].value
        )
    pool.close()
    old.close()


def test_dataset_evaluation_with_several_envs():
    n = 3
    world = swm.World(
        ID, num_envs=n, image_shape=(16, 16), max_episode_steps=4
    )
    world.set_policy(PushTWeakPolicy(seed=0))
    seen = {}
    reset = world.reset

    def spy(seed=None, options=None):
        reset(seed=seed, options=options)
        seen['state'] = world.infos['state'][:, 0].copy()
        seen['goal'] = world.infos['goal_state'][:, 0].copy()

    world.reset = spy
    episodes, starts = [2, 0, 1], [0, 1, 0]
    results = world.evaluate(
        dataset=_Dataset('swm/PushT-v1'),
        episodes_idx=episodes,
        start_steps=starts,
        goal_offset=2,
        eval_budget=2,
    )
    init = np.stack([_pusht_rows(e, t) for e, t in zip(episodes, starts)])
    goal = np.stack([_pusht_rows(e, t + 2) for e, t in zip(episodes, starts)])
    np.testing.assert_array_equal(seen['goal'], goal)
    for i in range(n):
        old = PushTDiscrete()
        obs, _ = old.reset(
            seed=0, options={'state': init[i], 'goal_state': goal[i]}
        )
        np.testing.assert_allclose(seen['state'][i], obs['state'])
        old.close()
    assert results['episode_successes'].shape == (n,)
    world.close()


def test_old_import_paths():
    from stable_worldmodel.envs.snv import SnvEnv

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        from stable_worldmodel.envs.pusht import env_discrete as old
    with pytest.warns(DeprecationWarning, match='deprecated'):
        importlib.reload(old)
    from stable_worldmodel.envs.pusht import PushTDiscrete as Shim

    assert Shim is old.PushTDiscrete
    env = Shim()
    assert isinstance(env, SnvEnv)
    assert env.action_space == gym.spaces.MultiDiscrete([16, 16])
    env.close()
