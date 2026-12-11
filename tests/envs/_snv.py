"""Helpers for the tests of the ids that run on stable-envs."""

import importlib
import warnings

import gymnasium as gym
import numpy as np
import pytest
import stable_envs as snv
import torch

import stable_worldmodel as swm
from stable_worldmodel.envs.snv import RECORDS
from stable_worldmodel.policy import RandomPolicy
from stable_worldmodel.world import EnvPool, SnvPool


def builds(cls: str) -> bool:
    """Whether the stable-envs class builds in this environment."""
    if cls not in snv.list_envs():
        return False
    try:
        snv.make(cls, num_envs=1).close()
    except (ImportError, RuntimeError):
        return False
    return True


SNV_IDS = sorted(k for k, r in RECORDS.items() if builds(r.cls))
"""The registered ids whose stable-envs class builds here."""


def mse(a, b) -> float:
    """Raw MSE of two arrays, such as uint8 frames."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(((a - b) ** 2).mean())


def actions(pool, n: int, seed: int = 0) -> list[np.ndarray]:
    """``n`` seeded batches of actions of ``pool``."""
    space = pool.action_space
    space.seed(seed)
    return [space.sample() for _ in range(n)]


def old_id(env_id: str, entry_point, /, **kwargs) -> str:
    """Register ``entry_point`` as ``swm-test/Old<name>`` once; return the id."""
    old = env_id.replace('swm/', 'swm-test/Old')
    if old not in gym.registry:
        gym.register(id=old, entry_point=entry_point, kwargs=kwargs)
    return old


def pair(env_id: str, old_env_id: str, /, num_envs=2, **kwargs):
    """A World of ``env_id`` on SnvPool and one of ``old_env_id`` on EnvPool."""
    kwargs.setdefault('image_shape', (32, 32))
    new = swm.World(env_id, num_envs=num_envs, **kwargs)
    old = swm.World(old_env_id, num_envs=num_envs, **kwargs)
    assert isinstance(new.envs, SnvPool) and isinstance(old.envs, EnvPool)
    return new, old


def random_step(world, seed=0, options=None) -> dict:
    """Reset ``world`` with ``seed``, take one RandomPolicy step; return the infos."""
    world.set_policy(RandomPolicy(seed=seed))
    world.reset(seed=seed, options=options)
    world.infos = world.envs.step(world.policy.get_action(world.infos))[-1]
    return world.infos


def _dtype(value):
    if torch.is_tensor(value):
        return np.dtype(str(value.dtype).removeprefix('torch.'))
    if isinstance(value, list):
        return type(value[0][0])
    return np.asarray(value).dtype


def assert_same_columns(new, old, dtype_keys=None, skip=()):
    """Assert that two World info dicts have the same keys, shapes and dtypes.

    ``env_name`` must be equal. ``dtype_keys`` limits the dtype check to
    those keys; ``skip`` keys are checked for presence only.
    """
    assert set(new) == set(old)
    for key, value in old.items():
        if key in skip:
            continue
        if key == 'env_name':
            assert new[key] == value
            continue
        if isinstance(value, list):
            assert isinstance(new[key], list), key
            assert len(new[key]) == len(value), key
        else:
            assert np.shape(new[key]) == np.shape(value), key
        if dtype_keys is None or key in dtype_keys:
            assert _dtype(new[key]) == _dtype(value), key


def assert_same(a, b, tolerance=None, err_msg=''):
    """Assert that ``a`` equals ``b``, or is close with the
    ``assert_allclose`` arguments ``tolerance``; booleans are always exact."""
    if tolerance and np.asarray(b).dtype != bool:
        np.testing.assert_allclose(a, b, err_msg=err_msg, **tolerance)
    else:
        np.testing.assert_array_equal(a, b, err_msg=err_msg)


def gym_lockstep(env, old, actions, seed=3, options=None, spaces=True):
    """Reset two Gymnasium envs with ``seed``, then step both with each
    of ``actions``. ``spaces`` also asserts that their spaces are equal.

    Yields:
        ``(t, new, old)``: the two ``reset`` outputs at ``t == 0``, then
        the two ``step`` outputs.
    """
    if spaces:
        assert env.observation_space == old.observation_space
        assert env.action_space == old.action_space
    reset = {'seed': seed, 'options': options}
    yield 0, env.reset(**reset), old.reset(**reset)
    for t, action in enumerate(actions, 1):
        yield t, env.step(action), old.step(action)


def assert_same_info(new, old, values=True, tolerance=None, skip=()):
    """Assert that two Gymnasium info dicts have the same keys and types.

    Arrays also have the same dtype and shape. ``values`` also compares
    the values with :func:`assert_same`; ``skip`` keys are checked for
    presence only. ``env_name`` must always be equal.
    """
    assert set(new) == set(old)
    for key, value in old.items():
        if key in skip:
            continue
        if key == 'env_name':
            assert new[key] == value
            continue
        if isinstance(value, np.ndarray):
            assert isinstance(new[key], np.ndarray), key
            assert new[key].dtype == value.dtype, key
            assert new[key].shape == value.shape, key
        else:
            assert type(new[key]) is type(value), key
        if values:
            assert_same(new[key], value, tolerance, key)


def rollout(pool, actions, keys, **reset) -> list[dict]:
    """The ``keys`` info columns after the reset of ``pool``, then the
    ``keys`` columns, reward, terminated and truncated of each step."""
    _, infos = pool.reset(**reset)
    out = [{k: np.copy(infos[k]) for k in keys}]
    for action in actions:
        _, reward, terminated, truncated, infos = pool.step(action)
        out.append(
            {
                **{k: np.copy(infos[k]) for k in keys},
                'reward': np.copy(reward),
                'terminated': np.copy(terminated),
                'truncated': np.copy(truncated),
            }
        )
    return out


def old_rollout(envs, actions, columns, seed, options=None) -> list[dict]:
    """:func:`rollout` of one Gymnasium env per row; row ``i`` resets with
    seed ``seed + i``. ``columns(obs, info)`` gives the columns of a row.
    Rewards are float32, as ``SnvPool.step`` gives them."""

    def stack(rows):
        return {k: np.stack([r[k] for r in rows])[:, None] for k in rows[0]}

    resets = [
        e.reset(seed=seed + i, options=options) for i, e in enumerate(envs)
    ]
    out = [stack([columns(*r) for r in resets])]
    for action in actions:
        steps = [e.step(a) for e, a in zip(envs, action, strict=True)]
        out.append(
            {
                **stack([columns(s[0], s[4]) for s in steps]),
                'reward': np.array([s[1] for s in steps], np.float32),
                'terminated': np.array([s[2] for s in steps]),
                'truncated': np.array([s[3] for s in steps]),
            }
        )
    return out


def assert_same_rollout(new, old, **tolerance):
    """Assert that two :func:`rollout` outputs are equal, or close with
    the ``assert_allclose`` arguments ``tolerance``."""
    assert len(new) == len(old)
    for t, (a, b) in enumerate(zip(new, old, strict=True)):
        for key in b:
            assert_same(a[key], b[key], tolerance, f'{key} {t}')


def assert_same_variation_space(new, old, value='init_value', **tolerance):
    """Assert that ``new`` has the leaves of the SWM space ``old``: the
    names, types, bounds, dtypes, shapes and the attribute ``value``."""
    assert isinstance(new, swm.spaces.Dict)
    assert sorted(new.names()) == sorted(old.names())
    for name in old.names():
        a = swm.utils.get_in(new, name.split('.'))
        b = swm.utils.get_in(old, name.split('.'))
        assert isinstance(b, type(a)), name
        if hasattr(b, 'n'):
            assert a.n == b.n, name
        else:
            assert a.dtype == b.dtype and a.shape == b.shape, name
            assert_same(a.low, b.low, tolerance, name)
            assert_same(a.high, b.high, tolerance, name)
        want = np.asarray(getattr(b, value), getattr(b, 'dtype', None))
        assert_same(getattr(a, value), want, tolerance, name)


def assert_deprecated_module(name: str):
    """Assert that importing the module ``name`` warns; return the module."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        module = importlib.import_module(name)
    with pytest.warns(DeprecationWarning, match='deprecated'):
        importlib.reload(module)
    return module


class FakeDataset:
    """A dataset whose step ``t`` of episode ``e`` has the columns
    ``row(e, t)``, with 16x16 ``pixels`` and zero ``action`` columns.

    Args:
        row: Callable ``(episode, step) -> {column: value}``.
        action_shape: Shape of one action.
    """

    def __init__(self, row, action_shape=(2,)):
        self.row = row
        self.action_shape = tuple(action_shape)
        self.column_names = ['pixels', *row(0, 0), 'action']

    def load_chunk(self, episodes, start, end):
        out = []
        for e, s0, s1 in zip(episodes, start, end, strict=True):
            rows = [self.row(int(e), t) for t in range(int(s0), int(s1))]
            chunk = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
            n = len(rows)
            chunk['pixels'] = torch.zeros(n, 3, 16, 16, dtype=torch.uint8)
            chunk['action'] = np.zeros((n, *self.action_shape), np.float32)
            out.append(chunk)
        return out


def lockstep(pool, olds, sync, act, infos, steps):
    """Step ``pool`` and one old env per env from the same states.

    Before each step, ``sync(old, pool, i)`` writes the state of env ``i``
    into ``olds[i]``. Both take the action ``act(infos)``.

    Yields:
        ``(k, action, pool_step, old_steps)``: the step index, the action,
        the ``pool.step`` output and the ``step`` output of each old env.
    """
    for k in range(steps):
        for i, old in enumerate(olds):
            sync(old, pool, i)
        action = act(infos)
        out = pool.step(action)
        infos = out[-1]
        yield k, action, out, [o.step(action[i]) for i, o in enumerate(olds)]
