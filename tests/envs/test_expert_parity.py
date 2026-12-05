"""The experts that read ``policy.state`` give the actions of the old
experts."""

import warnings

import gymnasium as gym
import numpy as np
import pytest

import stable_worldmodel as swm
from stable_worldmodel.policy import (
    DMCExpertPolicy,
    PushTWeakPolicy,
    TwoRoomExpert,
)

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


def _dmc_expert_files(tmp_path, env_id):
    """A small untrained SAC and its VecNormalize statistics."""
    import pickle

    sb3 = pytest.importorskip('stable_baselines3')
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    venv = VecNormalize(DummyVecEnv([lambda: gym.make(env_id)]))
    venv.reset()
    for _ in range(5):
        venv.step(np.zeros((1, *venv.action_space.shape)))
    model = sb3.SAC(
        'MlpPolicy', venv, policy_kwargs={'net_arch': [16]}, seed=0
    )
    model.save(tmp_path / 'sac.zip')
    venv.venv = None
    with open(tmp_path / 'stats.pkl', 'wb') as f:
        pickle.dump(venv, f)
    return str(tmp_path / 'sac.zip'), str(tmp_path / 'stats.pkl')


def test_dmc_expert_gives_the_old_actions(tmp_path):
    pytest.importorskip('mujoco', minversion='3.17')
    import torch

    from stable_worldmodel.envs.dmcontrol import ExpertPolicy

    from .legacy.dmc_expert import ExpertPolicy as LegacyDMCExpert

    env_id = 'swm/CartpoleDMControl-v0'
    ckpt, stats = _dmc_expert_files(tmp_path, env_id)
    new = DMCExpertPolicy(ckpt, stats, noise_std=0.1, seed=3)
    old = LegacyDMCExpert(ckpt, stats, noise_std=0.1, seed=3)
    assert ExpertPolicy is DMCExpertPolicy
    world = swm.World(env_id, num_envs=4, image_shape=(8, 8))
    new.set_env(world.envs)
    old.set_env(world.envs)
    _, infos = world.envs.reset(seed=0)
    for t in range(20):
        torch.manual_seed(t)
        action = new.get_action(infos)
        torch.manual_seed(t)
        expected = old.get_action(infos)
        assert action.dtype == expected.dtype
        np.testing.assert_array_equal(action, expected)
        _, _, _, _, infos = world.envs.step(action)
    world.close()
