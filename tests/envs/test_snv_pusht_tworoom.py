"""swm/PushT-v1 and swm/TwoRoom-v1 on stable-envs against the old SWM envs.

Each test starts the old env in the state of the new env, writes the new
state into the old env before each step, and steps both with the same
action, so each step compares one transition from the same state.
"""

import gymnasium as gym
import numpy as np
import pytest
from PIL import Image

from stable_worldmodel.envs.pusht.env import PushT as OldPushT
from stable_worldmodel.envs.two_room.env import TwoRoomEnv as OldTwoRoom
from stable_worldmodel.policy import PushTWeakPolicy, TwoRoomExpert
from stable_worldmodel.world import SnvPool

N = 4
STEPS = 12
# Raw MSE (uint8 scale) of the frames at 224, same states.
FRAME_MSE = {'swm/PushT-v1': 3.0, 'swm/TwoRoom-v1': 0.01}


def _mse(a, b):
    return float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())


def _old_values(space, values, i):
    """The variation of env ``i`` in the old env's leaf types."""
    out = {}
    for name in space.names():
        node = space
        for part in name.split('.'):
            node = node[part]
        value = np.asarray(values[name][i])
        if isinstance(node, gym.spaces.Discrete):
            out[name] = int(value.reshape(-1)[0])
        else:
            out[name] = value.astype(node.dtype).reshape(node.shape)
    return out


def _olds(env_id, pool, infos):
    """One old env per env of ``pool``, in the state of that env."""
    old_cls = CASES[env_id][0]
    olds = []
    for i in range(pool.num_envs):
        old = old_cls()
        options = {
            'variation': [],
            'variation_values': _old_values(
                old.variation_space, pool.variation_values(), i
            ),
        }
        if env_id == 'swm/PushT-v1':
            options['state'] = infos['state'][i, 0]
            options['goal_state'] = infos['goal_state'][i, 0]
        old.reset(seed=0, options=options)
        olds.append(old)
    return olds


def _pusht_sync(old, pool, i):
    """Put the bodies of the old env at the state of env ``i``."""
    s = pool.state
    obs = s.state[i].tolist()
    old.agent.position = obs[:2]
    old.block.position = obs[2:4]
    old.block.angle = obs[4]
    for body in ('agent', 'block'):
        base = f'current.body.{body}'
        target = getattr(old, body)
        target.velocity = tuple(s[f'{base}.velocity'][i].tolist())
        target.angular_velocity = float(s[f'{base}.angular_velocity'][i])
        # pymunk draws and collides the shapes at their cached poses.
        old.space.reindex_shapes_for_body(target)


def _two_room_sync(old, pool, i):
    import torch

    old.agent_position = torch.as_tensor(
        pool.state.agent.position[i].cpu().numpy(), dtype=torch.float32
    )


CASES = {
    'swm/PushT-v1': (OldPushT, _pusht_sync, PushTWeakPolicy),
    'swm/TwoRoom-v1': (OldTwoRoom, _two_room_sync, TwoRoomExpert),
}


@pytest.mark.parametrize('env_id', sorted(CASES))
def test_same_state_rollout_matches_the_old_env(env_id):
    _, sync, policy_cls = CASES[env_id]
    pool = SnvPool(env_id, num_envs=N)
    policy = policy_cls(seed=0)
    policy.set_env(pool)
    _, infos = pool.reset(seed=3)
    olds = _olds(env_id, pool, infos)
    worst = {'observation': 0.0, 'reward': 0.0}
    for _ in range(STEPS):
        for i, old in enumerate(olds):
            sync(old, pool, i)
        action = policy.get_action(infos)
        _, _, terminated, _, infos = pool.step(action)
        for i, old in enumerate(olds):
            obs, old_reward, old_terminated, _, _ = old.step(action[i])
            if env_id == 'swm/PushT-v1':
                new_obs, old_obs = infos['state'][i, 0], obs['state']
            else:
                new_obs, old_obs = infos['observation'][i, 0], obs.numpy()
            error = np.abs(new_obs - old_obs)
            if env_id == 'swm/PushT-v1':
                # Angles wrap at 2 pi.
                error[4] = min(error[4], 2 * np.pi - error[4])
            worst['observation'] = max(worst['observation'], error.max())
            worst['reward'] = max(
                worst['reward'], abs(infos['reward'][i, 0] - old_reward)
            )
            assert bool(terminated[i]) == bool(old_terminated)
            assert bool(infos['terminated'][i, 0]) == bool(old_terminated)
    print(f'{env_id} worst step error: {worst}')
    assert worst['observation'] < 1e-6, worst
    assert worst['reward'] < 1e-6, worst
    pool.close()


@pytest.mark.parametrize('env_id', sorted(CASES))
def test_frames_against_the_old_renderer(env_id):
    _, sync, policy_cls = CASES[env_id]
    pool = SnvPool(env_id, num_envs=N)
    policy = policy_cls(seed=1)
    policy.set_env(pool)
    _, infos = pool.reset(seed=5)
    olds = _olds(env_id, pool, infos)
    errors = []
    for _ in range(STEPS):
        for i, old in enumerate(olds):
            sync(old, pool, i)
        action = policy.get_action(infos)
        _, _, _, _, infos = pool.step(action)
        new = pool.env.render().numpy()
        for i, old in enumerate(olds):
            old.step(action[i])
            errors.append(_mse(new[i], old.render()))
    mse = float(np.mean(errors))
    print(f'{env_id} frame MSE at 224: {mse:.4f}')
    assert mse < FRAME_MSE[env_id]
    pool.close()


@pytest.mark.parametrize('env_id', sorted(CASES))
def test_resized_pixels_against_pil(env_id):
    pool = SnvPool(env_id, num_envs=N, image_shape=(64, 64))
    _, infos = pool.reset(seed=2)
    frames = pool.env.render().numpy()
    want = np.stack(
        [
            np.asarray(Image.fromarray(f).resize((64, 64), Image.BILINEAR))
            for f in frames
        ]
    )
    mse = _mse(infos['pixels'][:, 0], want)
    print(f'{env_id} batched resize vs PIL at 64: {mse:.4f}')
    assert mse < 1.0
    pool.close()


def test_pusht_settings_at_the_swm_defaults():
    pool = SnvPool(
        'swm/PushT-v1',
        num_envs=1,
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
    'kwargs',
    [{'block_cog': (0.0, 0.0)}, {'damping': 0.5}, {'relative': False}],
)
def test_pusht_settings_that_stable_envs_lacks_raise(kwargs):
    with pytest.raises(NotImplementedError, match='stable-envs PushT'):
        SnvPool('swm/PushT-v1', num_envs=1, **kwargs)


def test_pusht_state_option():
    pool = SnvPool('swm/PushT-v1', num_envs=2)
    state = np.array([100.0, 120.0, 300.0, 310.0, 0.5, 0.0, 0.0])
    _, infos = pool.reset(seed=0, options={'state': state})
    np.testing.assert_allclose(infos['state'][:, 0, :4], [state[:4]] * 2)
    with pytest.raises(NotImplementedError, match='per-env state'):
        pool.reset(options=[{'state': state}, {'state': state + 1}])
    pool.close()


def test_pusht_dataset_options():
    from stable_worldmodel.envs.snv.pusht import PushTAdapter

    state = np.arange(7.0)
    options = PushTAdapter.dataset_options(
        None, {'state': state}, {'goal_state': state + 1}
    )
    np.testing.assert_array_equal(options['state'], state)
    np.testing.assert_array_equal(options['goal_state'], state + 1)


def test_old_import_paths():
    from stable_worldmodel.envs.pusht.expert_policy import WeakPolicy
    from stable_worldmodel.envs.snv import RECORDS, Record, SnvEnv
    from stable_worldmodel.envs.two_room.expert_policy import ExpertPolicy
    from stable_worldmodel.policy import TwoRoomExpert
    from stable_worldmodel.world.snv_pool import SnvPool as Pool
    from stable_worldmodel.world.snv_pool import StateRouter

    assert WeakPolicy is PushTWeakPolicy and ExpertPolicy is TwoRoomExpert
    assert {'swm/PushT-v1', 'swm/TwoRoom-v1'} <= set(RECORDS)
    assert isinstance(RECORDS['swm/PushT-v1'], Record)
    assert Pool is SnvPool and SnvEnv and StateRouter
