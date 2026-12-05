"""swm/PushT-v1 and swm/TwoRoom-v1 on stable-envs against the old SWM envs.

Each test starts the old env in the state of the new env, writes the new
state into the old env before each step, and steps both with the same
action, so each step compares one transition from the same state.
"""

import gymnasium as gym
import numpy as np
import pytest
from PIL import Image

from stable_worldmodel.policy import PushTWeakPolicy, TwoRoomExpert
from stable_worldmodel.world import SnvPool

from .legacy.pusht import PushT as OldPushT
from .legacy.two_room import TwoRoomEnv as OldTwoRoom

N = 4
STEPS = 200
FRAME_STEPS = 50
# Raw MSE (uint8 scale) of the frames at 224, same states. PushT differs
# at the edge pixels of the block and goal polygons.
FRAME_MSE = {'swm/PushT-v1': 3.0, 'swm/TwoRoom-v1': 0.01}
# Largest error of one step from the same state. stable-envs ports the
# Pymunk contact solver, which differs from Pymunk numerically at contacts.
TOLERANCE = {'swm/PushT-v1': 1e-6, 'swm/TwoRoom-v1': 1e-6}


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


def _olds(env_id, pool, infos, **kwargs):
    """One old env per env of ``pool``, in the state of that env."""
    old_cls = CASES[env_id][0]
    olds = []
    for i in range(pool.num_envs):
        old = old_cls(**kwargs)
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
    old.block.angle = float(s.block.angle[i])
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


def _angle_error(a, b):
    error = np.abs(a - b) % (2 * np.pi)
    return np.minimum(error, 2 * np.pi - error)


def _step_errors(env_id, infos, i, obs, info):
    """``{name: largest error}`` of env ``i`` against the old step."""
    if env_id == 'swm/TwoRoom-v1':
        return {
            'observation': np.abs(
                infos['observation'][i, 0] - obs.numpy()
            ).max(),
            'distance_to_target': abs(
                infos['distance_to_target'][i, 0] - info['distance_to_target']
            ),
        }
    state = np.abs(infos['state'][i, 0] - obs['state'])
    state[4] = _angle_error(infos['state'][i, 0, 4], obs['state'][4])
    pose = np.abs(infos['block_pose'][i, 0] - info['block_pose'])
    pose[2] = _angle_error(infos['block_pose'][i, 0, 2], info['block_pose'][2])
    return {
        'observation': state.max(),
        'pos_agent': np.abs(
            infos['pos_agent'][i, 0] - info['pos_agent']
        ).max(),
        'block_pose': pose.max(),
    }


def _rollout(env_id, pool, policy, steps, seed, absolute=False, **kwargs):
    """Step ``pool`` and one old env per env from the same states.

    Returns the largest error of each compared value, the number of steps
    with a block contact (PushT) and the number of terminations.

    A PushT row with a contact at reset keeps the Pymunk solver cache of the
    old env's own reset, which the sync does not write, so its first step
    is not compared numerically.
    """
    sync = CASES[env_id][1]
    policy.set_env(pool)
    _, infos = pool.reset(seed=seed)
    olds = _olds(env_id, pool, infos, **kwargs)
    worst = {'reward': 0.0}
    contacts = terminations = 0
    first = np.zeros(pool.num_envs, bool)
    if env_id == 'swm/PushT-v1':
        first = infos['n_contacts'][:, 0] > 0
    for k in range(steps):
        for i, old in enumerate(olds):
            sync(old, pool, i)
        action = policy.get_action(infos)
        if absolute:
            agent = pool.state.agent.position.cpu().numpy()
            action = np.clip(agent + 100 * action, 0, 512).astype(np.float32)
        _, _, terminated, _, infos = pool.step(action)
        for i, old in enumerate(olds):
            obs, old_reward, old_terminated, _, info = old.step(action[i])
            if not (k == 0 and first[i]):
                errors = _step_errors(env_id, infos, i, obs, info)
                errors['reward'] = abs(infos['reward'][i, 0] - old_reward)
                for name, v in errors.items():
                    worst[name] = max(worst.get(name, 0.0), float(v))
            assert bool(terminated[i]) == bool(old_terminated)
            assert bool(infos['terminated'][i, 0]) == bool(old_terminated)
            terminations += bool(old_terminated)
            if env_id == 'swm/PushT-v1':
                assert infos['n_contacts'][i, 0] == info['n_contacts']
                contacts += info['n_contacts'] > 0
    return worst, contacts, terminations


@pytest.mark.parametrize('env_id', sorted(CASES))
def test_same_state_rollout_matches_the_old_env(env_id):
    pool = SnvPool(env_id, num_envs=N)
    policy = CASES[env_id][2](seed=0)
    worst, contacts, terminations = _rollout(env_id, pool, policy, STEPS, 3)
    print(
        f'{env_id} worst step error: {worst}, contact steps: {contacts}, '
        f'terminations: {terminations}'
    )
    if env_id == 'swm/PushT-v1':
        assert contacts > 0
    else:
        assert terminations > 0
    assert max(worst.values()) < TOLERANCE[env_id], worst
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
    env_id = 'swm/PushT-v1'
    pool = SnvPool(env_id, num_envs=2, **kwargs)
    worst, contacts, _ = _rollout(
        env_id,
        pool,
        PushTWeakPolicy(seed=1),
        100,
        7,
        absolute=kwargs.get('relative') is False,
        **kwargs,
    )
    print(f'PushT {kwargs} worst step error: {worst}, contacts: {contacts}')
    assert contacts > 0
    assert max(worst.values()) < TOLERANCE[env_id], worst
    pool.close()


def test_pusht_absolute_action_space():
    pool = SnvPool('swm/PushT-v1', num_envs=2, relative=False)
    space = pool.single_action_space
    np.testing.assert_array_equal(space.low, [0, 0])
    np.testing.assert_array_equal(space.high, [512, 512])
    pool.close()


@pytest.mark.parametrize('env_id', sorted(CASES))
def test_frames_against_the_old_renderer(env_id):
    """Frames of the same states: the old env takes the state of each new
    env before each step (its bodies, not a reset, which would step the
    Pymunk space once), both envs step, and the frames are compared."""
    _, sync, policy_cls = CASES[env_id]
    pool = SnvPool(env_id, num_envs=N, image_shape=(64, 64))
    policy = policy_cls(seed=1)
    policy.set_env(pool)
    _, infos = pool.reset(seed=5)
    olds = _olds(env_id, pool, infos)
    errors = {224: [], 64: []}
    for _ in range(FRAME_STEPS):
        for i, old in enumerate(olds):
            sync(old, pool, i)
        action = policy.get_action(infos)
        _, _, _, _, infos = pool.step(action)
        new = pool.frames(np.arange(N)).numpy()
        for i, old in enumerate(olds):
            old.step(action[i])
            frame = old.render()
            errors[224].append(_mse(new[i], frame))
            small = Image.fromarray(frame).resize((64, 64), Image.BILINEAR)
            errors[64].append(_mse(infos['pixels'][i, 0], np.asarray(small)))
    mse = {size: float(np.mean(v)) for size, v in errors.items()}
    print(
        f'{env_id} same-state frame MSE over {len(errors[224])} frames: '
        f'224x224 {mse[224]:.4f}, 64x64 {mse[64]:.4f}'
    )
    assert mse[224] < FRAME_MSE[env_id]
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


def test_pusht_state_option_per_env():
    pool = SnvPool('swm/PushT-v1', num_envs=2)
    state = np.array([100.0, 120.0, 300.0, 310.0, 0.5, 0.0, 0.0])
    _, infos = pool.reset(seed=0, options={'state': state})
    np.testing.assert_allclose(infos['state'][:, 0, :4], [state[:4]] * 2)
    _, infos = pool.reset(seed=0, options={'state': state[:5] + 1})
    np.testing.assert_allclose(infos['state'][:, 0, :5], [state[:5] + 1] * 2)
    other = state + [10, 10, -20, -20, 0.25, 0, 0]
    _, infos = pool.reset(
        seed=0,
        options=[
            {'state': state, 'goal_state': other},
            {'state': other, 'goal_state': state},
        ],
    )
    np.testing.assert_allclose(
        infos['state'][:, 0, :5], [state[:5], other[:5]]
    )
    np.testing.assert_array_equal(infos['goal_state'][:, 0], [other, state])
    pool.close()


def _pusht_rows(episode, t):
    """A PushT state of episode ``episode`` at step ``t``."""
    return np.array(
        [150 + 40 * episode + t, 160, 260 + 20 * episode, 250, 0.3 * episode]
        + [0.0, 0.0]
    )


class _Dataset:
    """Episodes of 4 steps with the columns of a PushT or TwoRoom dataset."""

    def __init__(self, env_id):
        self.env_id = env_id
        if env_id == 'swm/PushT-v1':
            self.column_names = ['pixels', 'state', 'proprio', 'action']
        else:
            self.column_names = ['pixels', 'pos_agent', 'action']

    def load_chunk(self, episodes, start, end):
        import torch

        out = []
        for e, s0, s1 in zip(episodes, start, end, strict=True):
            steps = range(int(s0), int(s1))
            n = len(steps)
            row = {
                'pixels': torch.zeros(n, 3, 16, 16, dtype=torch.uint8),
                'action': np.zeros((n, 2), np.float32),
            }
            if self.env_id == 'swm/PushT-v1':
                state = np.stack([_pusht_rows(int(e), t) for t in steps])
                row['state'] = state
                row['proprio'] = np.concatenate(
                    [state[:, :2], state[:, -2:]], 1
                )
            else:
                row['pos_agent'] = np.array(
                    [[40.0 + 10 * int(e) + t, 60.0] for t in steps],
                    np.float32,
                )
            out.append(row)
        return out


@pytest.mark.parametrize('env_id', sorted(CASES))
def test_dataset_evaluation_with_several_envs(env_id):
    import stable_worldmodel as swm

    n = 3
    world = swm.World(
        env_id, num_envs=n, image_shape=(16, 16), max_episode_steps=4
    )
    world.set_policy(CASES[env_id][2](seed=0))
    seen = {}
    reset = world.reset

    def spy(seed=None, options=None):
        reset(seed=seed, options=options)
        seen['state'] = world.infos['state'][:, 0].copy()
        seen['goal'] = world.infos['goal_state'][:, 0].copy()

    world.reset = spy
    episodes = [2, 0, 1]
    results = world.evaluate(
        dataset=_Dataset(env_id),
        episodes_idx=episodes,
        start_steps=[0, 1, 0],
        goal_offset=2,
        eval_budget=2,
    )
    starts = [0, 1, 0]
    if env_id == 'swm/PushT-v1':
        init = np.stack([_pusht_rows(e, t) for e, t in zip(episodes, starts)])
        goal = np.stack(
            [_pusht_rows(e, t + 2) for e, t in zip(episodes, starts)]
        )
        np.testing.assert_allclose(seen['state'][:, :5], init[:, :5])
        np.testing.assert_array_equal(seen['goal'], goal)
        for i in range(n):
            old = OldPushT()
            obs, _ = old.reset(
                seed=0, options={'state': init[i], 'goal_state': goal[i]}
            )
            np.testing.assert_allclose(seen['state'][i], obs['state'])
            old.close()
    else:
        init = [[40.0 + 10 * e + t, 60.0] for e, t in zip(episodes, starts)]
        goal = [[42.0 + 10 * e + t, 60.0] for e, t in zip(episodes, starts)]
        np.testing.assert_allclose(seen['state'], init)
        np.testing.assert_allclose(seen['goal'], goal)
    assert results['episode_successes'].shape == (n,)
    world.close()


def test_old_import_paths():
    import importlib
    import warnings

    from stable_worldmodel.envs.snv import RECORDS, Record, SnvEnv

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        from stable_worldmodel.envs.pusht import expert_policy as old_pusht
        from stable_worldmodel.envs.two_room import (
            expert_policy as old_two_room,
        )
    for module in (old_pusht, old_two_room):
        with pytest.warns(DeprecationWarning, match='deprecated'):
            importlib.reload(module)
    WeakPolicy, ExpertPolicy = old_pusht.WeakPolicy, old_two_room.ExpertPolicy
    from stable_worldmodel.policy import TwoRoomExpert
    from stable_worldmodel.world.snv_pool import SnvPool as Pool
    from stable_worldmodel.world.snv_pool import StateRouter

    assert WeakPolicy is PushTWeakPolicy and ExpertPolicy is TwoRoomExpert
    assert {'swm/PushT-v1', 'swm/TwoRoom-v1'} <= set(RECORDS)
    assert isinstance(RECORDS['swm/PushT-v1'], Record)
    assert Pool is SnvPool and SnvEnv and StateRouter


def test_two_room_reset_columns_equal_the_stable_envs_outputs():
    """The reset row of the observation and of ``distance_to_target``
    copies the stable-envs task outputs, which stable-envs gives for a
    State only in a step; this checks the copy against them."""
    pool = SnvPool('swm/TwoRoom-v1', num_envs=8)
    for seed in range(4):
        _, infos = pool.reset(seed=seed, options={'variation': ['all']})
        out = pool.env._outputs(pool.env.get_state())
        np.testing.assert_array_equal(
            infos['observation'][:, 0], out['observation'].numpy()
        )
        np.testing.assert_array_equal(
            infos['distance_to_target'][:, 0],
            out['info', 'distance_to_target'].numpy(),
        )
    pool.close()


def test_old_classes_make_the_stable_envs_env():
    import importlib
    import warnings

    from stable_worldmodel.envs.snv import SnvEnv

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        from stable_worldmodel.envs.pusht import env as pusht_env
        from stable_worldmodel.envs.two_room import env as two_room_env
        from stable_worldmodel.envs.two_room import legacy_env
    for module in (pusht_env, two_room_env, legacy_env):
        with pytest.warns(DeprecationWarning, match='deprecated'):
            importlib.reload(module)
    with pytest.warns(DeprecationWarning, match='PushT'):
        env = pusht_env.PushT(None, 0, False, 96)
    assert isinstance(env, SnvEnv)
    env.reset(seed=0)
    assert env.render().shape == (96, 96, 3)
    env.close()
    with pytest.warns(DeprecationWarning, match='TwoRoomEnv'):
        env = two_room_env.TwoRoomEnv('rgb_array', True)
    env.reset(seed=0)
    assert int(env.variation_space['rendering']['render_target'].value) == 1
    env.close()
    with pytest.warns(DeprecationWarning, match='TwoRoomEnv'):
        env = legacy_env.TwoRoomEnv(64)
    env.reset(seed=0)
    assert env.render().shape == (64, 64, 3)
    env.close()
    from stable_worldmodel.envs import pusht, two_room

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        assert pusht.PushT is pusht_env.PushT
        assert two_room.TwoRoomEnv is two_room_env.TwoRoomEnv
