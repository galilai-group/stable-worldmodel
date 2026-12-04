"""SnvPool: the ``EnvPool`` interface over one batched stable-envs env.

``World`` uses it for the ``swm/*`` ids in
:data:`stable_worldmodel.envs.snv.RECORDS`. One ``stable_envs`` environment
steps every env, so there is no Gymnasium env per row. The pool records the
info columns that ``MegaWrapper`` records for the Gymnasium ids. Policies
read the state through :attr:`SnvPool.state`; ``pool.envs[i].unwrapped``
still works for one release and reads ``pool.state[i]``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from typing_extensions import deprecated

from stable_worldmodel.envs.snv import RECORDS, Record
from stable_worldmodel.wrapper.default import _resolve_resample


def _numpy(value, batch: int) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.ndim and value.shape[0] == batch:
        return value
    return np.broadcast_to(value, (batch, *value.shape)).copy()


class StateRouter:
    """Read-only view of the state of every env at this step.

    A name is read, in this order, from the State fields (a chain of names
    reads the one field whose name ends with it, as ``stable_envs.Fields``
    does), from the names of the id's record, and from the variation
    leaves. ``state.agent.position`` is a ``(num_envs, ...)`` tensor and
    ``state[i]`` is env ``i``, with NumPy values. ``state['a.b']`` reads
    the chain ``a.b``.

    Raises:
        AttributeError: If a name is not a field, a record name, a variation
            leaf, or a part of one of them.
        ValueError: If a chain ends more than one State field and the record
            does not name it.
    """

    __slots__ = ('_fields', '_names', '_variation', '_chain')

    def __init__(
        self,
        fields,
        names: dict,
        variation: dict[str, torch.Tensor],
        chain: tuple[str, ...] = (),
    ):
        object.__setattr__(self, '_fields', fields)
        object.__setattr__(self, '_names', names)
        object.__setattr__(self, '_variation', variation)
        object.__setattr__(self, '_chain', chain)

    def __getattr__(self, name: str):
        if name.startswith('_'):
            raise AttributeError(name)
        try:
            return self._resolve((*self._chain, name))
        except KeyError as error:
            raise AttributeError(error.args[0]) from None

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._resolve((*self._chain, *key.split('.')))
        return _Row(self, key)

    def __setattr__(self, name, value):
        raise AttributeError('the state is read-only')

    def __dir__(self):
        names = {*self._names, *self._variation}
        n = len(self._chain)
        parts = {
            k.split('.')[n]
            for k in names
            if k.split('.')[:n] == list(self._chain) and k.count('.') >= n
        }
        try:
            node = self._fields['.'.join(self._chain)] if n else None
            parts |= set(dir(self._fields if node is None else node))
        except (KeyError, ValueError, TypeError):
            pass
        return sorted(parts)

    def __repr__(self):
        return f'StateRouter({".".join(self._chain) or "<root>"})'

    def _resolve(self, chain: tuple[str, ...]):
        import stable_envs as snv

        dotted = '.'.join(chain)
        ambiguous = None
        node = None
        try:
            value = self._fields[dotted]
            if isinstance(value, snv.Fields):
                node = value
            else:
                return value
        except KeyError:
            pass
        except ValueError as error:
            ambiguous = error
        if dotted in self._names:
            entry = self._names[dotted]
            if isinstance(entry, str):
                return self._root()[entry]
            return entry(self._root()) if callable(entry) else entry
        if dotted in self._variation:
            return self._variation[dotted]
        if ambiguous is not None:
            raise ambiguous
        prefix = dotted + '.'
        if node is not None or any(
            k.startswith(prefix) for k in (*self._names, *self._variation)
        ):
            return StateRouter(
                self._fields, self._names, self._variation, chain
            )
        raise KeyError(f'the state has no name {dotted!r}')

    def _root(self) -> StateRouter:
        if not self._chain:
            return self
        return StateRouter(self._fields, self._names, self._variation)


class _Row:
    """One env of a :class:`StateRouter`; values are NumPy arrays."""

    __slots__ = ('_node', '_index')

    def __init__(self, node, index):
        self._node = node
        self._index = index

    def __getattr__(self, name: str):
        if name.startswith('_'):
            raise AttributeError(name)
        return self._wrap(getattr(self._node, name))

    def __getitem__(self, key: str):
        return self._wrap(self._node[key])

    def __dir__(self):
        return dir(self._node)

    def _wrap(self, value):
        if torch.is_tensor(value):
            return _Vec.of(value[self._index].detach().cpu().numpy())
        if isinstance(value, StateRouter):
            return _Row(value, self._index)
        return value


class _Vec(np.ndarray):
    """A row value; a 2-vector also has ``.x`` and ``.y``."""

    @classmethod
    def of(cls, array: np.ndarray):
        return array.view(cls) if array.shape == (2,) else array

    @property
    def x(self):
        return self[0]

    @property
    def y(self):
        return self[1]


class _LegacyEnv:
    """``pool.envs[i]``: reads go to ``pool.state[i]``."""

    _WRITES = frozenset(
        {
            'reset_options_from_dataset',
            'set_new_target',
            '_set_state',
            '_set_goal_state',
        }
    )

    def __init__(self, pool: SnvPool, index: int):
        self._pool = pool
        self._index = index

    @property
    @deprecated('env.envs[i].unwrapped is deprecated; read policy.state[i]')
    def unwrapped(self):
        return self

    @property
    def spec(self):
        return self._pool.spec

    @property
    def action_space(self):
        return self._pool.single_action_space

    @property
    def variation_space(self):
        return _LegacyVariation(self._pool, self._index, ())

    def __getattr__(self, name: str):
        if name in self._WRITES:
            raise NotImplementedError(
                f'{name}: envs that run on stable-envs do not support '
                'this call; reset with options instead'
            )
        if name.startswith('_'):
            raise AttributeError(name)
        return getattr(self._pool.state[self._index], name)


class _LegacyVariation:
    """``variation_space['a']['b'].value`` of one env."""

    def __init__(self, pool: SnvPool, index: int, path: tuple[str, ...]):
        self._pool = pool
        self._index = index
        self._path = path

    def __getitem__(self, key: str) -> _LegacyVariation:
        return _LegacyVariation(self._pool, self._index, (*self._path, key))

    @property
    def value(self):
        leaf = self._pool.variation_values()['.'.join(self._path)]
        return leaf[self._index]


class SnvPool:
    """``EnvPool`` interface over one ``stable_envs`` environment.

    ``reset`` and ``step`` return the info columns that ``MegaWrapper``
    gives for the Gymnasium ids, stacked as ``(num_envs, 1, ...)``.

    Args:
        env_name: ``swm/*`` id with a record in
            :data:`stable_worldmodel.envs.snv.RECORDS`.
        num_envs: Number of envs.
        image_shape: ``(H, W)`` of ``pixels`` and ``goal``. None records no
            ``pixels`` and keeps ``goal`` at the size it is drawn.
        max_episode_steps: Steps after which an env is truncated, or None.
        image_resample: PIL resample mode of ``pixels`` and ``goal``.
        image_transform: Callable applied to each ``pixels`` PIL image.
        goal_transform: Callable applied to each ``goal`` PIL image.
        **kwargs: SWM constructor arguments of the id, or stable-envs
            constructor arguments.
    """

    def __init__(
        self,
        env_name: str,
        num_envs: int,
        image_shape: tuple[int, int] | None = None,
        max_episode_steps: int | None = None,
        image_resample: str | int | None = None,
        image_transform: Callable | None = None,
        goal_transform: Callable | None = None,
        **kwargs: Any,
    ):
        import stable_envs as snv

        self.record: Record = RECORDS[env_name]
        self.spec = gym.spec(env_name)
        self.env = snv.make(
            self.record.cls,
            num_envs=num_envs,
            **self.record.make_kwargs(kwargs),
        )
        self.image_shape = image_shape
        self.max_episode_steps = max_episode_steps
        self._resample = _resolve_resample(image_resample)
        self._transforms = {'pixels': image_transform, 'goal': goal_transform}
        self.seeds = np.zeros(num_envs, dtype=np.int64)
        self._steps = np.zeros(num_envs, dtype=np.int64)
        self._ids = np.zeros(num_envs, dtype=np.int64)
        self._rng = np.random.default_rng()
        self._watch: list[str] = []
        self._state = None
        self._variation: dict[str, torch.Tensor] = {}
        self._variation_np: dict[str, np.ndarray] | None = None
        self._columns: tuple[str, ...] = ()
        self._router: StateRouter | None = None
        self._infos: dict[str, Any] | None = None
        spec = self.env.action_spec
        low, high = (
            np.broadcast_to(np.asarray(v, np.float32), spec.shape)
            for v in (spec.low, spec.high)
        )
        self.single_action_space = gym.spaces.Box(low, high, dtype=np.float32)
        self.action_space = gym.vector.utils.batch_space(
            self.single_action_space, num_envs
        )
        self.single_observation_space = self.record.observation_space
        self.observation_space = gym.vector.utils.batch_space(
            self.single_observation_space, num_envs
        )
        self._leaves = {}
        for path in self.env.variation_names:
            node = self.env.variation_space
            for part in path.split('.'):
                node = node[part]
            self._leaves[path] = (tuple(node.shape), np.dtype(node.dtype))

    @property
    def num_envs(self) -> int:
        """Number of envs in the pool."""
        return self.env.num_envs

    @property
    def variation_space(self):
        """Variation space of the stable-envs environment."""
        return self.env.variation_space

    @property
    def single_variation_space(self):
        """Alias of ``variation_space``."""
        return self.variation_space

    @property
    def state(self) -> StateRouter:
        """Read-only state of every env at this step."""
        if self._state is None:
            raise RuntimeError('reset the pool before you read its state')
        if self._router is None:
            import stable_envs as snv

            self._router = StateRouter(
                snv.Fields(self._state), self.record.names, self._variation
            )
        return self._router

    @property
    @deprecated('env.envs is deprecated; read policy.state')
    def envs(self) -> list[_LegacyEnv]:
        return [_LegacyEnv(self, i) for i in range(self.num_envs)]

    def variation_values(self) -> dict[str, np.ndarray]:
        """``{leaf: (num_envs, ...) array}`` of the variation of each env."""
        if self._variation_np is None:
            self._variation_np = {
                k: v.cpu().numpy() for k, v in self._variation.items()
            }
        return self._variation_np

    def reset(
        self,
        seed: int | list[int | None] | None = None,
        options: dict | list[dict | None] | None = None,
        mask: np.ndarray | None = None,
    ) -> tuple[None, dict]:
        """Reset envs and return the stacked info dict.

        Args:
            seed: Base int (env ``i`` gets ``seed + i``), one seed or None
                per env, or None.
            options: Reset options of the stable-envs environment, the same
                for every env.
            mask: If given, only the envs where ``mask[i]`` is true reset.
                The others keep their state and info.
        """
        if isinstance(options, list | tuple):
            if any(o != options[0] for o in options):
                raise NotImplementedError(
                    f'{self.spec.id} on stable-envs takes the same reset '
                    'options for every env'
                )
            options = options[0]
        if options and list(options.get('variation', ())) == ['all']:
            options = {**options, 'variation': list(self.env.variation_names)}
        rows = self._rows(mask)
        seeds = self._seed_list(seed)
        if mask is None and (seed is None or isinstance(seed, int)):
            state = self.env.reset(seed=seed, options=options)
        else:
            state = self._reset_rows(rows, seeds, options)
        for i in np.flatnonzero(rows):
            if seeds[i] is not None:
                self.seeds[i] = seeds[i]
        if options and 'variation' in options:
            self._watch = list(options['variation'])
        self._set_state(state)
        self._variation = self._read_variation()
        self._variation_np = None
        self._steps[rows] = 0
        for i in np.flatnonzero(rows):
            rng = (
                self._rng
                if seeds[i] is None
                else np.random.default_rng(seeds[i])
            )
            self._ids[i] = rng.integers(0, np.iinfo(np.int64).max)
        idx = np.flatnonzero(rows)
        b = self.num_envs
        images = self._images('pixels', self.env.render, idx)
        if self.record.goal:
            images.update(self._goal_images(idx))
        self._write(
            idx,
            images,
            full=mask is None,
            action=np.full(self.action_space.shape, np.nan, np.float32),
            reward=np.full(b, np.nan),
            terminated=np.zeros(b, bool),
            truncated=np.zeros(b, bool),
        )
        return None, self._infos

    def step(
        self, actions: np.ndarray, mask: np.ndarray | None = None
    ) -> tuple[None, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Step envs and return ``(None, rewards, terminateds, truncateds, infos)``.

        Args:
            actions: ``(num_envs, ...)`` actions, one per env.
            mask: If given, only the envs where ``mask[i]`` is true step.
                The others keep their state and info, and get zero reward
                and no termination or truncation.
        """
        rows = self._rows(mask)
        actions = np.asarray(actions, dtype=np.float32)
        held = np.where(
            rows.reshape(-1, *([1] * (actions.ndim - 1))), actions, 0
        )
        tensor = torch.as_tensor(
            held, dtype=self.env.action_spec.dtype, device=self.env.device
        )
        out = self.env.step(
            tensor,
            rows=None if mask is None else rows,
            states=None,
            frames=slice(-1, None) if self.image_shape else None,
        )
        self._set_state(out['state'])
        b = self.num_envs
        keys = out.keys()
        reward = (
            _numpy(out['reward'], b).astype(np.float32)
            if 'reward' in keys
            else np.zeros(b, np.float32)
        )
        terminated = (
            _numpy(out['terminated'], b).astype(bool)
            if 'terminated' in keys
            else np.zeros(b, bool)
        )
        truncated = (
            _numpy(out['truncated'], b).astype(bool)
            if 'truncated' in keys
            else np.zeros(b, bool)
        )
        self._steps[rows] += 1
        if self.max_episode_steps is not None:
            truncated |= self._steps >= self.max_episode_steps
        reward[~rows] = 0
        terminated[~rows] = False
        truncated[~rows] = False
        idx = np.flatnonzero(rows)
        frames = (lambda: out['frames'][:, 0]) if self.image_shape else None
        self._write(
            idx,
            self._images('pixels', frames, idx),
            action=held,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
        )
        return None, reward, terminated, truncated, self._infos

    def get_episode_data(self, index: int) -> dict | None:
        """Episode data of env ``index``; these envs have none."""
        return None

    def close(self):
        """Release the stable-envs environment."""
        self.env.close()

    @property
    def columns(self) -> tuple[str, ...]:
        """Info columns read from the state at the last reset or step."""
        return self._columns

    def _rows(self, mask) -> np.ndarray:
        if mask is None:
            return np.ones(self.num_envs, bool)
        return np.asarray(mask, dtype=bool).reshape(self.num_envs)

    def _seed_list(self, seed) -> list[int | None]:
        b = self.num_envs
        if seed is None:
            return [None] * b
        if isinstance(seed, int | np.integer):
            return [int(seed) + i for i in range(b)]
        seeds = [None if s is None else int(s) for s in seed]
        if len(seeds) != b:
            raise ValueError(f'expected {b} seeds, got {len(seeds)}')
        return seeds

    def _reset_rows(self, rows, seeds, options):
        """Reset the selected rows.

        A row with a seed starts the episode that the seed starts in a full
        reset. Classes without per-row seeds reset once for each seed base.
        """
        if self.env.row_seeds:
            picked = [s if r else None for s, r in zip(seeds, rows)]
            return self.env.reset(seed=picked, options=options, rows=rows)
        groups: dict[int | None, list[int]] = {}
        for i in np.flatnonzero(rows):
            if seeds[i] is not None and seeds[i] < i:
                raise ValueError(
                    f'{self.spec.id}: the seed of env {i} must be at least '
                    f'{i}, got {seeds[i]}'
                )
            base = None if seeds[i] is None else seeds[i] - int(i)
            groups.setdefault(base, []).append(int(i))
        state = None
        for base, group in groups.items():
            state = self.env.reset(seed=base, options=options, rows=group)
        return self.env.get_state() if state is None else state

    def _set_state(self, state):
        self._state = state
        self._router = None

    def _read_variation(self) -> dict[str, torch.Tensor]:
        values = self.env.get_variation().detach().clone()
        out = {}
        for path, offset, width in self.env.variation_space.flat_layout():
            shape, dtype = self._leaves[path]
            leaf = values[:, offset : offset + width]
            torch_dtype = torch.from_numpy(np.empty(0, dtype)).dtype
            out[path] = leaf.reshape(-1, *shape).to(torch_dtype)
        return out

    def _goal_images(self, idx: np.ndarray) -> dict[str, list]:
        mask = torch.zeros(self.num_envs, dtype=torch.bool)
        mask[torch.as_tensor(idx)] = True
        goal = self.env.goal_render_state(self._state)
        frames = self.env.render(goal[mask])
        return self._images(
            'goal', lambda: frames, np.arange(len(idx)), always=True
        )

    def _images(self, key, frames, idx, always=False) -> dict[str, list]:
        if frames is None or not len(idx):
            return {}
        if self.image_shape is None and not always:
            return {}
        from PIL import Image

        frames = frames()[torch.as_tensor(idx)].cpu().numpy()
        transform = self._transforms[key]
        out = []
        for frame in frames:
            if self.image_shape is None:
                out.append(frame)
                continue
            image = Image.fromarray(frame)
            height, width = self.image_shape
            resample = (
                self._resample
                if self._resample is not None
                else Image.BILINEAR
            )
            image = image.resize((width, height), resample)
            out.append(
                transform(image) if transform is not None else np.array(image)
            )
        return {key: out}

    def _state_columns(self) -> dict[str, np.ndarray]:
        b = self.num_envs
        state = self.state
        record = self.record
        cols = {
            k: _numpy(state[k], b) for k in (*record.observation, *record.info)
        }
        if record.source_info:
            info = self.env.source_info(self._state)
            for k in info.keys():
                cols[k] = _numpy(info[k], b)
        self._columns = tuple(cols)
        if self._watch:
            values = self.variation_values()
            for key in self._watch:
                value = values[key] if key in values else state[key]
                cols[f'variation.{key}'] = _numpy(value, b)
        return cols

    def _write(self, idx, images, full=False, **values):
        b = self.num_envs
        cols = self._state_columns()
        cols.update(values)
        cols['step_idx'] = self._steps.copy()
        cols['id'] = self._ids.copy()
        if full or self._infos is None:
            infos: dict[str, Any] = {
                k: np.empty((b, 1, *v.shape[1:]), v.dtype)
                for k, v in cols.items()
            }
            for k, rows in images.items():
                first = rows[0]
                if torch.is_tensor(first):
                    infos[k] = torch.empty(
                        (b, 1, *first.shape), dtype=first.dtype
                    )
                else:
                    infos[k] = np.empty((b, 1, *first.shape), first.dtype)
            infos['env_name'] = [[self.record.env_name] for _ in range(b)]
            self._infos = infos
        for k, v in cols.items():
            if k in self._infos:
                self._infos[k][idx, 0] = v[idx]
        for k, rows in images.items():
            if k in self._infos:
                buf = self._infos[k]
                for j, i in enumerate(idx):
                    buf[i, 0] = rows[j]
