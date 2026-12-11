"""The experts that read ``policy.state`` give the actions of the old
experts, which read ``env.envs[i].unwrapped``."""

import warnings

import numpy as np

import stable_worldmodel as swm
from stable_worldmodel.policy import PushTWeakPolicy, TwoRoomExpert

from .legacy.pusht_expert import WeakPolicy as LegacyWeakPolicy
from .legacy.two_room_expert import ExpertPolicy as LegacyTwoRoomExpert


def _compare(env_id, new, old, steps, atol, **reset):
    world = swm.World(env_id, num_envs=6, image_shape=(8, 8))
    new.set_env(world.envs)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        old.set_env(world.envs)
    _, infos = world.envs.reset(**reset)
    for _ in range(steps):
        action = new.get_action(infos)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            expected = old.get_action(infos)
        assert action.dtype == expected.dtype
        np.testing.assert_allclose(action, expected, rtol=0, atol=atol)
        _, _, terminated, truncated, infos = world.envs.step(action)
        done = terminated | truncated
        if done.any():
            _, infos = world.envs.reset(mask=done)
    world.close()


def test_pusht_weak_policy_gives_the_old_actions():
    _compare(
        'swm/PushT-v1',
        PushTWeakPolicy(dist_constraint=50, seed=3),
        LegacyWeakPolicy(dist_constraint=50, seed=3),
        steps=20,
        atol=0,
        seed=0,
    )


def test_pusht_discrete_weak_policy_gives_the_old_actions():
    _compare(
        'swm/PushT-Discrete-v1',
        PushTWeakPolicy(dist_constraint=50, seed=3),
        LegacyWeakPolicy(dist_constraint=50, seed=3),
        steps=20,
        atol=0,
        seed=0,
    )


def test_two_room_expert_gives_the_old_actions():
    for seed in range(4):
        _compare(
            'swm/TwoRoom-v1',
            TwoRoomExpert(action_noise=0.1, seed=seed),
            LegacyTwoRoomExpert(action_noise=0.1, seed=seed),
            steps=40,
            atol=1e-6,
            seed=seed * 10,
        )
