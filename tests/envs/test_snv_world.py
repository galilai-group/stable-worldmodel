"""World on stable-envs: the pool, the state router and the old paths."""

import warnings

import gymnasium as gym
import numpy as np
import pytest
import torch
from torchvision.transforms.v2.functional import resize

import stable_worldmodel as swm
from stable_worldmodel.policy import (
    PushTWeakPolicy,
    RandomPolicy,
    TwoRoomExpert,
)
from stable_worldmodel.world import SnvPool
from stable_worldmodel.wrapper.visual import _PixelTransform

from ._snv import (
    SNV_IDS,
    actions,
    assert_same_columns,
    assert_same_info,
    gym_lockstep,
    old_id,
    pair,
    random_step,
)
from .legacy.pusht import PushT as OldPushT
from .legacy.two_room import TwoRoomEnv as OldTwoRoom

OLD = {'swm/PushT-v1': OldPushT, 'swm/TwoRoom-v1': OldTwoRoom}
OLD_IDS = sorted(OLD)


@pytest.mark.parametrize('env_id', SNV_IDS)
def test_world_uses_one_batched_env(env_id):
    world = swm.World(env_id, num_envs=3, image_shape=(32, 32))
    assert isinstance(world.envs, SnvPool)
    assert world.envs.num_envs == 3
    assert world.envs.action_space.shape[:1] == (3,)
    world.close()


@pytest.mark.parametrize('env_id', OLD_IDS)
def test_info_columns_match_the_gymnasium_path(env_id):
    new, old = pair(env_id, old_id(env_id, OLD[env_id]))
    assert_same_columns(random_step(new), random_step(old))
    new.close()
    old.close()


@pytest.mark.parametrize('env_id', OLD_IDS)
@pytest.mark.parametrize('options', [None, {'variation': ['all']}])
def test_gym_make_info_matches_the_old_env(env_id, options):
    env = gym.make(env_id)
    old = gym.make(old_id(env_id, OLD[env_id]))
    steps = [env.action_space.sample()]
    run = gym_lockstep(env, old, steps, seed=0, options=options, spaces=False)
    for _, out, old_out in run:
        assert_same_info(out[-1], old_out[-1], values=False)
    env.close()
    old.close()


@pytest.mark.parametrize('env_id', SNV_IDS)
def test_collect_round_trip(env_id, tmp_path):
    world = swm.World(
        env_id, num_envs=2, image_shape=(32, 32), max_episode_steps=5
    )
    world.set_policy(RandomPolicy(seed=0))
    world.collect(tmp_path / 'data.lance', episodes=3, seed=0, progress=False)
    space = world.envs.single_observation_space
    names = world.envs.record.observation
    world.close()
    ds = swm.data.load_dataset(str(tmp_path / 'data.lance'))
    ep = ds.load_episode(0)
    assert len(ds.lengths) == 3 and max(ds.lengths) <= 6
    n = int(ds.lengths[0])
    assert tuple(ep['pixels'].shape) == (n, 3, 32, 32)
    shapes = {'observation': space.shape}
    if isinstance(space, gym.spaces.Dict):
        shapes = {k: space[k].shape for k in names}
    for name in names:
        # The dataset keeps observation arrays of rank 2 or more flat.
        flat = (n, int(np.prod(shapes[name])))
        assert tuple(ep[name].shape) in ((n, *shapes[name]), flat), name


def test_pusht_collect_round_trip(tmp_path):
    world = swm.World(
        'swm/PushT-v1', num_envs=2, image_shape=(32, 32), max_episode_steps=5
    )
    world.set_policy(PushTWeakPolicy(seed=0))
    world.collect(tmp_path / 'pusht.lance', episodes=3, seed=0, progress=False)
    world.close()
    ds = swm.data.load_dataset(str(tmp_path / 'pusht.lance'))
    ep = ds.load_episode(0)
    assert ds.lengths.tolist() == [6, 6, 6]
    assert tuple(ep['goal'].shape) == (6, 3, 32, 32)


def _resized(frames, shape):
    chw = frames.permute(0, 3, 1, 2)
    return resize(chw, list(shape), antialias=True).permute(0, 2, 3, 1)


@pytest.mark.parametrize('env_id', OLD_IDS)
def test_default_draws_at_the_swm_size_and_resizes_the_batch(env_id):
    pool = SnvPool(env_id, num_envs=3, image_shape=(32, 32))
    _, infos = pool.reset(seed=0)
    assert pool.env.frame_spec.shape == (224, 224, 3)
    assert infos['pixels'].shape == (3, 1, 32, 32, 3)
    np.testing.assert_array_equal(
        infos['pixels'][:, 0], _resized(pool.env.render(), (32, 32)).numpy()
    )
    _, _, _, _, infos = pool.step(np.zeros((3, 2), np.float32))
    np.testing.assert_array_equal(
        infos['pixels'][:, 0], _resized(pool.env.render(), (32, 32)).numpy()
    )
    if 'goal' in infos:
        goal = pool.env.render(pool.env.goal_render_state(pool._state))
        np.testing.assert_array_equal(
            infos['goal'][:, 0], _resized(goal, (32, 32)).numpy()
        )
    pool.close()


def test_non_square_frames_are_resized():
    pool = SnvPool('swm/PushT-v1', num_envs=2, image_shape=(48, 32))
    _, infos = pool.reset(seed=0)
    assert infos['pixels'].shape == (2, 1, 48, 32, 3)
    assert infos['goal'].shape == (2, 1, 48, 32, 3)
    np.testing.assert_array_equal(
        infos['pixels'][:, 0], _resized(pool.env.render(), (48, 32)).numpy()
    )
    pool.close()


def test_transforms_take_the_batch():
    def transform(batch):
        assert batch.ndim == 4
        return batch.float() / 255

    pool = SnvPool(
        'swm/PushT-v1',
        num_envs=2,
        image_shape=(16, 16),
        image_transform=transform,
        goal_transform=lambda image: np.asarray(image)[..., 0],
    )
    _, infos = pool.reset(seed=0)
    assert tuple(infos['pixels'].shape) == (2, 1, 3, 16, 16)
    assert infos['pixels'].dtype == torch.float32
    assert tuple(infos['goal'].shape) == (2, 1, 16, 16)
    pool.step(np.zeros((2, 2), np.float32), mask=np.array([True, False]))
    pool.close()


def test_router_and_deprecated_path():
    world = swm.World('swm/TwoRoom-v1', num_envs=3, image_shape=(32, 32))
    policy = TwoRoomExpert(seed=0)
    world.set_policy(policy)
    world.reset(seed=0)
    s = policy.state
    assert tuple(s.agent.position.shape) == (3, 2)
    assert tuple(s.door.position.shape) == (3, 3)
    assert tuple(s['door.size'].shape) == (3, 3)
    assert s.wall_pos == 112.0
    assert float(s[1].agent.position.x) == float(s.agent.position[1, 0])
    assert float(s[1].agent.position.y) == float(s.agent.position[1, 1])
    with pytest.raises(AttributeError, match='agent.nope'):
        s.agent.nope
    with pytest.raises(AttributeError):
        s.agent = None
    with pytest.warns(DeprecationWarning):
        row = world.envs.envs[1]
    with pytest.warns(DeprecationWarning):
        env = row.unwrapped
    np.testing.assert_array_equal(
        env.agent.position, s.agent.position[1].cpu().numpy()
    )
    assert int(env.variation_space['door']['number'].value) == int(
        s.door.number[1]
    )
    with pytest.raises(NotImplementedError, match='_set_state'):
        env._set_state(np.zeros(2))
    world.close()


def test_pusht_router_names():
    world = swm.World('swm/PushT-v1', num_envs=2, image_shape=(32, 32))
    world.set_policy(PushTWeakPolicy(seed=0))
    world.reset(seed=0)
    s = world.policy.state
    torch.testing.assert_close(s.agent.position, s.current.body.agent.position)
    torch.testing.assert_close(s.state, s.current.observation)
    np.testing.assert_array_equal(
        world.infos['state'][:, 0], s.state.cpu().numpy()
    )
    assert s.action_scale == 100
    with pytest.raises(ValueError, match='ambiguous'):
        s.center_of_gravity
    world.close()


def _copies(infos):
    return {
        k: np.copy(v)
        for k, v in infos.items()
        if k not in ('env_name', 'id', 'render_time')
    }


@pytest.mark.parametrize('env_id', SNV_IDS)
def test_partial_reset_starts_the_seeded_episode(env_id):
    options = {'variation': ['all']}
    pool = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    before = _copies(pool.reset(seed=10, options=options)[1])
    _, infos = pool.reset(
        seed=[None, 21, None], options=options, mask=np.array([0, 1, 0])
    )
    after = _copies(infos)
    assert pool.seeds.tolist() == [10, 21, 12]
    fresh = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    want = _copies(fresh.reset(seed=20, options=options)[1])
    for key, value in after.items():
        np.testing.assert_array_equal(value[[0, 2]], before[key][[0, 2]], key)
        np.testing.assert_array_equal(value[1], want[key][1], key)
    for action in actions(pool, 20):
        a, b = pool.step(action)[-1], fresh.step(action)[-1]
        for name in pool.record.observation:
            np.testing.assert_array_equal(a[name][1], b[name][1], name)
    pool.close()
    fresh.close()


@pytest.mark.parametrize('env_id', SNV_IDS)
def test_masked_step_holds_the_other_envs(env_id):
    pool = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    pool.reset(seed=0)
    first, second = actions(pool, 2)
    pool.step(first)
    held = {k: np.copy(v) for k, v in pool._infos.items() if k != 'env_name'}
    mask = np.array([True, False, True])
    _, reward, terminated, truncated, infos = pool.step(second, mask=mask)
    assert reward[1] == 0 and not terminated[1] and not truncated[1]
    for key, value in held.items():
        np.testing.assert_array_equal(infos[key][1], value[1], err_msg=key)
    assert infos['step_idx'][:, 0].tolist() == [2, 1, 2]
    pool.close()


@pytest.mark.parametrize('env_id', OLD_IDS)
def test_gym_make_returns_one_env(env_id):
    env = gym.make(env_id)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    obs, reward, terminated, truncated, info = env.step(
        env.action_space.sample()
    )
    assert isinstance(reward, float) and isinstance(terminated, bool)
    assert env.render().shape == (224, 224, 3)
    np.testing.assert_array_equal(
        env.unwrapped.agent.position,
        env.unwrapped.state.agent.position[0].cpu().numpy(),
    )
    env.close()


def test_evaluate_seeds_each_episode():
    world = swm.World(
        'swm/TwoRoom-v1', num_envs=2, image_shape=(16, 16), max_episode_steps=8
    )
    world.set_policy(TwoRoomExpert(seed=0))
    results = world.evaluate(episodes=4, seed=0)
    assert results['seeds'].tolist() == [0, 1, 2, 3]
    world.close()


class _Invert(_PixelTransform):
    def _apply(self, frame):
        return 255 - frame


class _CountResets(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.resets = 0

    def reset(self, **kwargs):
        self.resets += 1
        return self.env.reset(**kwargs)


class _Hold(gym.ActionWrapper):
    def action(self, action):
        return action


def test_unsupported_settings_raise():
    with pytest.raises(NotImplementedError, match='pre_wrappers'):
        swm.World(
            'swm/PushT-v1',
            num_envs=1,
            image_shape=(8, 8),
            pre_wrappers=[lambda e: e],
        )
    with pytest.raises(NotImplementedError, match='ActionWrapper'):
        swm.World(
            'swm/PushT-v1',
            num_envs=1,
            image_shape=(8, 8),
            extra_wrappers=[_Hold],
        )


def test_extra_wrappers_change_the_info_of_each_env():
    plain = SnvPool('swm/PushT-v1', num_envs=2, image_shape=(16, 16))
    wrapped = SnvPool(
        'swm/PushT-v1',
        num_envs=2,
        image_shape=(16, 16),
        extra_wrappers=[
            _Invert,
            lambda e: gym.wrappers.TransformReward(e, lambda r: 2 * r),
            lambda e: gym.wrappers.FrameStackObservation(e, 2),
            _CountResets,
        ],
    )
    _, want = plain.reset(seed=0)
    _, got = wrapped.reset(seed=0)
    np.testing.assert_array_equal(got['pixels'], 255 - want['pixels'])
    actions = np.zeros(plain.action_space.shape, np.float32)
    _, reward, *_, want = plain.step(actions)
    _, doubled, *_, got = wrapped.step(actions)
    np.testing.assert_array_equal(got['pixels'], 255 - want['pixels'])
    np.testing.assert_array_equal(doubled, 2 * reward)
    np.testing.assert_array_equal(
        got['reward'][:, 0], 2 * want['reward'][:, 0]
    )
    wrapped.reset(seed=1, mask=np.array([True, False]))
    assert [env.resets for env in wrapped._wrapped] == [2, 1]
    plain.close()
    wrapped.close()


def test_group_names_also_give_the_group_column():
    world = swm.World('swm/TwoRoom-v1', num_envs=2, image_shape=(8, 8))
    world.reset(seed=0, options={'variation': ['agent']})
    old = OldTwoRoom().variation_space['agent'].value
    for i in range(2):
        group = world.infos['variation.agent'][i][0]
        assert set(group) == set(old)
        for leaf, value in group.items():
            np.testing.assert_array_equal(
                value, world.infos[f'variation.agent.{leaf}'][i, 0]
            )
    world.close()


def test_variation_columns():
    world = swm.World('swm/PushT-v1', num_envs=2, image_shape=(8, 8))
    world.set_policy(RandomPolicy(seed=0))
    world.reset(seed=0, options={'variation': ['all']})
    values = world.envs.variation_values()
    for name in world.envs.single_variation_space.names():
        np.testing.assert_array_equal(
            world.infos[f'variation.{name}'][:, 0], values[name]
        )
    world.close()
    world = swm.World('swm/TwoRoom-v1', num_envs=2, image_shape=(8, 8))
    world.reset(seed=0, options={'variation': ['agent.position']})
    np.testing.assert_array_equal(
        world.infos['variation.agent.position'][:, 0],
        world.infos['state'][:, 0],
    )
    world.close()


def test_two_room_render_target_draws_the_target():
    frames = {}
    for flag in (False, True):
        pool = SnvPool(
            'swm/TwoRoom-v1',
            num_envs=2,
            image_shape=(64, 64),
            render_target=flag,
        )
        _, infos = pool.reset(seed=0)
        frames[flag] = (infos['pixels'].copy(), infos['state'].copy())
        assert int(pool.variation_values()['rendering.render_target'][0]) == (
            int(flag)
        )
        pool.close()
    np.testing.assert_array_equal(frames[False][1], frames[True][1])
    assert (frames[False][0] != frames[True][0]).any()


@pytest.mark.parametrize(
    'names', [['all'], ['door'], ['wall.axis', 'agent.position']]
)
def test_two_room_samples_variation(names):
    world = swm.World('swm/TwoRoom-v1', num_envs=4, image_shape=(8, 8))
    world.set_policy(TwoRoomExpert(seed=0))
    world.reset(seed=0, options={'variation': names})
    values = world.envs.variation_values()
    leaves = world.envs.variation_space.names()
    watched = [
        k
        for k in leaves
        if names == ['all']
        or k in names
        or any(k.startswith(n + '.') for n in names)
    ]
    assert watched
    for name in watched:
        np.testing.assert_array_equal(
            world.infos[f'variation.{name}'][:, 0], values[name]
        )
    world.evaluate(episodes=4, seed=0, options={'variation': names})
    world.close()


def test_policy_state_raises_for_an_env_without_state():
    policy = RandomPolicy()
    policy.set_env(object())
    with pytest.raises(AttributeError, match='does not support policy.state'):
        policy.state


def test_deprecated_path_does_not_warn_for_policies_that_read_state():
    world = swm.World('swm/PushT-v1', num_envs=2, image_shape=(8, 8))
    world.set_policy(PushTWeakPolicy(seed=0))
    world.reset(seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        world.policy.get_action(world.infos)
    world.close()
