"""Helpers for the tests of the ids that run on stable-envs."""

import numpy as np
import stable_envs as snv
import torch

from stable_worldmodel.envs.snv import RECORDS


def builds(cls: str) -> bool:
    """Whether the stable-envs class builds here; the MuJoCo 3.17 families
    build in the mujoco-317 CI job only."""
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
