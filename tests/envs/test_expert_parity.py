"""The experts that read ``policy.state`` give the actions of the old
experts, which read ``env.envs[i].unwrapped``."""

import warnings
from importlib.metadata import version

import numpy as np
import pytest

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


def _ogbench_pair(env_id, new, old, steps, seed):
    """Two pools from one seed: the new expert drives one, the old expert
    (through ``env.envs[i].unwrapped``) the other."""
    worlds = [
        swm.World(
            env_id, num_envs=3, image_shape=(8, 8), mode='data_collection'
        )
        for _ in range(2)
    ]
    new.set_env(worlds[0].envs)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        old.set_env(worlds[1].envs)
    infos = [w.envs.reset(seed=seed)[1] for w in worlds]
    for t in range(steps):
        np.random.seed(t)
        action = new.get_action(infos[0])
        np.random.seed(t)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            expected = old.get_action(infos[1])
        np.testing.assert_array_equal(action, expected, err_msg=str(t))
        infos = [w.envs.step(action)[-1] for w in worlds]
    for w in worlds:
        w.close()


@pytest.mark.parametrize('env_id', ['swm/OGBCube-v0', 'swm/OGBScene-v0'])
@pytest.mark.parametrize('policy_type', ['markov_oracle', 'plan_oracle'])
def test_ogbench_expert_gives_the_old_actions(env_id, policy_type):
    pytest.importorskip('ogbench')
    if version('mujoco') != '3.17.0':
        pytest.skip('needs the ogbench extra')
    from stable_worldmodel.policy import OGBenchExpert

    from .legacy.ogbench_expert import ExpertPolicy as LegacyOGBenchExpert

    _ogbench_pair(
        env_id,
        OGBenchExpert(policy_type=policy_type, seed=1),
        LegacyOGBenchExpert(policy_type=policy_type, seed=1),
        steps=120,
        seed=0,
    )
