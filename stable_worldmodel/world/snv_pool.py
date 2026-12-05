"""SnvPool: the ``EnvPool`` interface over one batched stable-envs env.

``World`` uses it for the ``swm/*`` ids in
:data:`stable_worldmodel.envs.snv.RECORDS`. One ``stable_envs`` environment
steps every env, so there is no Gymnasium env per row. The pool records the
info columns that ``MegaWrapper`` records for the Gymnasium ids. Policies
read the state through :attr:`SnvPool.state`; ``pool.envs[i].unwrapped``
still works for one release and reads ``pool.state[i]``.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from typing_extensions import deprecated

from stable_worldmodel.envs.snv import RECORDS, Record
from stable_worldmodel.wrapper.default import _resolve_resample

_INTERPOLATION = {0: 'nearest', 2: 'bilinear', 3: 'bicubic'}


def _numpy(value, batch: int) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.ndim and value.shape[0] == batch:
        return value
    return np.broadcast_to(value, (batch, *value.shape)).copy()


class StateRouter:
    """Read-only view of the state of every env at this step.

    A name is read, in this order, from the names of the id's record, from
    the State fields (a chain of names reads the one field whose name ends
    with it, as ``stable_envs.Fields`` does), and from the variation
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
        if dotted in self._names:
            entry = self._names[dotted]
            if isinstance(entry, str):
                return self._root()[entry]
            return entry(self._root()) if callable(entry) else entry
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
            'set_target_qpos',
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

    By default stable-envs draws ``pixels`` and ``goal`` at the size that
    the SWM env drew (``Record.render_size``), and the pool resizes the
    whole batch once on the env device, as ``MegaWrapper`` resized each
    frame with PIL. With ``native_render=True`` and a square
    ``image_shape``, stable-envs draws the frames at ``image_shape`` and
    there is no resize, unless the class draws one fixed size.

    Args:
        env_name: ``swm/*`` id with a record in
            :data:`stable_worldmodel.envs.snv.RECORDS`.
        num_envs: Number of envs.
        image_shape: ``(H, W)`` of ``pixels`` and ``goal``. None records no
            ``pixels`` and keeps ``goal`` at the size it is drawn.
        max_episode_steps: Steps after which an env is truncated, or None.
        image_resample: ``'nearest'``, ``'bilinear'`` (default) or
            ``'bicubic'``, or the PIL constant of one of them. It applies
            only when the frames are resized; frames drawn at
            ``image_shape`` are not resampled.
        native_render: Whether stable-envs draws the frames at a square
            ``image_shape``. False (default) draws them at the SWM size and
            resizes them.
        image_transform: Callable applied to ``pixels``. It gets the
            ``(n, 3, H, W)`` uint8 batch; if it fails on a batch, it gets
            each frame as a PIL image, as in ``MegaWrapper``.
        goal_transform: Callable applied to ``goal``, as ``image_transform``.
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
        native_render: bool = False,
        **kwargs: Any,
    ):
        import stable_envs as snv

        self.record: Record = RECORDS[env_name]
        self.spec = gym.spec(env_name)
        self.env_name = self.record.env_name
        if self.record.env_ids:
            self.env_name = kwargs.get('env_id', self.env_name)
        self.cls, kwargs = self.record.resolve(kwargs)
        kwargs, variation = self.record.make_kwargs(kwargs)
        if image_shape is not None:
            image_shape = tuple(int(n) for n in image_shape)
            native = getattr(snv, self.cls).native_size
            size = self.record.render_size
            square = image_shape[0] == image_shape[1]
            if native_render and square and native in (None, image_shape[0]):
                size = image_shape[0]
            kwargs.setdefault('size', size)
        self.env = snv.make(self.cls, num_envs=num_envs, **kwargs)
        if variation:
            self.env.set_variation(variation)
        self.image_shape = image_shape
        self.max_episode_steps = max_episode_steps
        self._resample = _resolve_resample(image_resample)
        self._transforms = {'pixels': image_transform, 'goal': goal_transform}
        self._batched = {'pixels': True, 'goal': True}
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
        self._colors = {
            name: np.tile(np.asarray(c[3], np.float32), (num_envs, 1))
            for name, c in self.record.colors.items()
        }
        self._swm = {
            name: np.tile(
                leaf.default(), (num_envs,) + (1,) * leaf.default().ndim
            )
            for name, leaf in self.record.leaves.items()
        }
        self._extra: dict[str, Any] = {}
        self._untargeted = set(self.record.untargeted.get(self.cls, ()))
        self._swm_space = None
        spec = self.env.action_spec
        self._discrete = spec.discrete_n is not None
        if self._discrete:
            self.single_action_space = gym.spaces.Discrete(
                int(spec.discrete_n), start=int(spec.low)
            )
        else:
            low, high = (
                np.broadcast_to(np.asarray(v, np.float32), spec.shape)
                for v in (spec.low, spec.high)
            )
            self.single_action_space = gym.spaces.Box(
                low, high, dtype=self.record.action_dtype
            )
        self.action_space = gym.vector.utils.batch_space(
            self.single_action_space, num_envs
        )
        self.single_observation_space = self.record.task_spaces.get(
            self.cls, self.record.observation_space
        )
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
        """Variation space of the env.

        It is the space of the stable-envs environment, or, for an id whose
        record has ``colors`` or ``leaves``, the SWM space with the SWM leaf
        names.
        """
        if not (self.record.colors or self.record.leaves):
            return self.env.variation_space
        if self._swm_space is None:
            self._swm_space = self._make_swm_space()
        return self._swm_space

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

            names = {**self.record.names, **self._extra}
            self._router = StateRouter(
                snv.Fields(self._state), names, self._variation
            )
        return self._router

    @property
    @deprecated('env.envs is deprecated; read policy.state')
    def envs(self) -> list[_LegacyEnv]:
        return [_LegacyEnv(self, i) for i in range(self.num_envs)]

    @property
    def columns(self) -> tuple[str, ...]:
        """Info columns read from the state at the last reset or step."""
        return self._columns

    def variation_values(self) -> dict[str, np.ndarray]:
        """``{leaf: (num_envs, ...) array}`` of the variation of each env."""
        if self._variation_np is None:
            self._variation_np = {
                k: v.cpu().numpy() for k, v in self._variation.items()
            }
            self._variation_np.update(self._colors)
        return self._variation_np

    def reset(
        self,
        seed: int | list[int | None] | None = None,
        options: dict | list[dict | None] | None = None,
        mask: np.ndarray | None = None,
    ) -> tuple[None, dict]:
        """Reset envs and return the stacked info dict.

        A reset env with a seed starts the episode that this seed starts in
        a full reset.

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
        watch = (options or {}).get('variation')
        rows = self._rows(mask)
        values, given = self._seeds(seed)
        colors, swm = {}, {}
        swm_options = dict(options or {})
        if self.record.colors:
            options, colors = self._color_options(options, rows, values, given)
        if self.record.leaves:
            options, swm = self._leaf_options(options, rows, values, given)
        hooks = self.record.hooks
        if hooks is not None:
            options = hooks.reset_options(self, swm_options, options, rows)
        if mask is None and not isinstance(seed, list | tuple | np.ndarray):
            state = self.env.reset(
                seed=None if seed is None else int(seed), options=options
            )
        else:
            picked = np.where(rows & given, values, None)
            state = self.env.reset(seed=picked, options=options, rows=rows)
        if hooks is not None:
            state = hooks.after_reset(self, state, swm_options, rows)
        self.seeds[rows & given] = values[rows & given]
        self._colors.update(colors)
        self._swm.update(swm)
        if watch is not None:
            self._watch = self._watched(watch)
        self._set_state(state)
        if hooks is not None:
            self._extra = hooks.names(self, state, None)
        self._variation = self._read_variation()
        self._variation_np = None
        idx = np.flatnonzero(rows)
        self._steps[idx] = 0
        self._ids[idx] = self._rng.integers(
            0, np.iinfo(np.int64).max, len(idx)
        )
        images = {}
        if self.image_shape is not None:
            images['pixels'] = self._frames('pixels', self.env.render()[idx])
        if self.record.goal:
            goal = self.env.goal_render_state(self._state)
            pick = torch.zeros(self.num_envs, dtype=torch.bool)
            pick[idx] = True
            images['goal'] = self._frames('goal', self.env.render(goal[pick]))
        b = self.num_envs
        self._write(
            idx,
            images,
            full=mask is None,
            action=self._no_action(),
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
        b = self.num_envs
        if self._discrete:
            held = np.where(rows, np.asarray(actions).reshape(b), 0)
            held = held.astype(np.int64)
            env_actions = held.reshape(b, 1)
        else:
            actions = np.asarray(actions, dtype=self.single_action_space.dtype)
            held = np.where(
                rows.reshape(-1, *([1] * (actions.ndim - 1))), actions, 0
            )
            env_actions = held
        tensor = torch.as_tensor(
            env_actions,
            dtype=self.env.action_spec.dtype,
            device=self.env.device,
        )
        out = self.env.step(
            tensor,
            rows=None if mask is None else rows,
            states=None,
            frames=slice(-1, None) if self.image_shape else None,
        )
        self._set_state(out['state'])
        if self.record.hooks is not None:
            self._extra = self.record.hooks.names(self, out['state'], out)
        keys = out.keys()
        reward = (
            _numpy(out['reward'], b).astype(np.float64)
            if 'reward' in keys
            else np.zeros(b)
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
        images = {}
        if self.image_shape is not None:
            images['pixels'] = self._frames('pixels', out['frames'][idx, 0])
        self._write(
            idx,
            images,
            action=held,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
        )
        return (
            None,
            reward.astype(np.float32),
            terminated,
            truncated,
            self._infos,
        )

    def get_episode_data(self, index: int) -> dict | None:
        """Episode data of env ``index``; these envs have none."""
        return None

    def _no_action(self) -> np.ndarray:
        """The ``action`` column after a reset, as ``MegaWrapper`` gives it.

        A NaN cast to int64 is the int64 minimum.
        """
        if self._discrete:
            return np.full(self.action_space.shape, np.iinfo(np.int64).min)
        return np.full(
            self.action_space.shape, np.nan, self.single_action_space.dtype
        )

    def _color_leaves(self) -> list[str]:
        """SWM leaves of an id with ``colors``: physics, then colours."""
        physics = [
            k for k in self.env.variation_names if k.startswith('physics.')
        ]
        return physics + list(self.record.colors)

    def _make_swm_space(self):
        from stable_worldmodel import spaces as swm_spaces

        groups: dict[str, dict] = {}
        for path, leaf in self.record.leaves.items():
            group, name = path.split('.', 1)
            groups.setdefault(group, {})[name] = leaf.space()
        for path in self._color_leaves() if self.record.colors else ():
            group, name = path.split('.', 1)
            if path in self.record.colors:
                _, low, high, default = self.record.colors[path]
                space = swm_spaces.Box(
                    low=low,
                    high=high,
                    shape=(3,),
                    dtype=np.float32,
                    init_value=np.asarray(default, np.float32),
                )
            else:
                node = self.env.variation_space
                for part in path.split('.'):
                    node = node[part]
                space = swm_spaces.Box(
                    low=np.asarray(node.low, np.float32),
                    high=np.asarray(node.high, np.float32),
                    shape=tuple(node.shape),
                    dtype=np.float32,
                    init_value=np.asarray(node.init_value, np.float32),
                )
            groups.setdefault(group, {})[name] = space
        return swm_spaces.Dict(
            {k: swm_spaces.Dict(v) for k, v in groups.items()}
        )

    def _color_options(self, options, rows, seeds, given):
        """Reset options for stable-envs, and the SWM colours they set.

        SWM draws its colour leaves in its own ranges, one stream per row
        seed and leaf, and passes them to stable-envs as per-row
        ``variation_values`` of its colour leaves. A reset env takes the
        default of each colour that the options do not name.

        Returns:
            The stable-envs options, and ``{SWM leaf: (num_envs, 3)}``
            colours to keep once the reset succeeds.
        """
        out = dict(options or {})
        names = out.get('variation')
        values = dict(out.get('variation_values', {}))
        sampled = []
        if isinstance(names, list | tuple):
            sampled = self._watched(names)
            out['variation'] = [n for n in sampled if n not in self._colors]
        idx = np.flatnonzero(rows)
        b = self.num_envs
        colors = {}
        for name, (leaves, low, high, default) in self.record.colors.items():
            new = self._colors[name].copy()
            new[idx] = default
            set_here = name in sampled or name in values
            if name in sampled:
                tag = zlib.crc32(name.encode())
                for i in idx:
                    rng = (
                        np.random.default_rng((int(seeds[i]), tag))
                        if given[i]
                        else self._rng
                    )
                    new[i] = rng.uniform(low, high, 3)
            if name in values:
                value = np.asarray(values.pop(name), np.float32)
                value = value.reshape(-1, 3)
                new[idx] = value[idx] if len(value) == b > 1 else value[0]
            if set_here:
                u8 = (np.clip(new, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
                for leaf in leaves:
                    values[leaf] = u8
            colors[name] = new
        if values:
            out['variation_values'] = values
        else:
            out.pop('variation_values', None)
        return out, colors

    def _leaf_options(self, options, rows, seeds, given):
        """Reset options for stable-envs, and the SWM leaves they set.

        SWM draws the leaves that ``variation`` names in their SWM ranges,
        one stream per row seed and leaf, and takes ``variation_values`` in
        SWM names. A reset env takes the default of every other leaf. The
        stable-envs options set each leaf with a ``target`` in every row.

        Returns:
            The stable-envs options, and ``{SWM leaf: (num_envs, ...)}``
            values to keep once the reset succeeds.

        Raises:
            ValueError: If a name is not an SWM leaf or group, or a value
                is out of its leaf's space.
        """
        out = dict(options or {})
        names = out.pop('variation', None)
        given_values = dict(out.pop('variation_values', None) or {})
        sampled = []
        if isinstance(names, list | tuple):
            sampled = self._watched(names)
        leaves = self.record.leaves
        unknown = sorted({*sampled, *given_values} - set(leaves), key=str)
        if unknown:
            raise ValueError(
                f'{self.spec.id} has no variation leaves {unknown}'
            )
        idx = np.flatnonzero(rows)
        b = self.num_envs
        swm, values = {}, {}
        for name, leaf in leaves.items():
            new = self._swm[name].copy()
            new[idx] = leaf.default()
            if name in sampled:
                tag = zlib.crc32(name.encode())
                for i in idx:
                    rng = (
                        np.random.default_rng((int(seeds[i]), tag))
                        if given[i]
                        else self._rng
                    )
                    new[i] = leaf.sample(rng)
            if name in given_values:
                value = np.asarray(given_values[name], leaf.value_dtype)
                value = value.reshape(-1, *leaf.value_shape)
                new[idx] = value[idx] if len(value) == b > 1 else value[0]
            if not leaf.contains(new[idx]):
                raise ValueError(
                    f'{self.spec.id}: {name} values {new[idx].tolist()} '
                    'are out of the variation space'
                )
            swm[name] = new
            if leaf.target is not None and name not in self._untargeted:
                values[leaf.target] = leaf.convert(new)
        out['variation_values'] = values
        return out, swm

    def close(self):
        """Release the stable-envs environment."""
        self.env.close()

    def _rows(self, mask) -> np.ndarray:
        if mask is None:
            return np.ones(self.num_envs, bool)
        return np.asarray(mask, dtype=bool).reshape(self.num_envs)

    def _seeds(self, seed) -> tuple[np.ndarray, np.ndarray]:
        """``(seeds, given)``: the int64 seed of each env and whether it has
        one."""
        b = self.num_envs
        if seed is None:
            return np.zeros(b, np.int64), np.zeros(b, bool)
        if isinstance(seed, int | np.integer):
            return int(seed) + np.arange(b), np.ones(b, bool)
        seeds = np.asarray(list(seed), dtype=object)
        if seeds.shape != (b,):
            raise ValueError(f'expected {b} seeds, got {len(seeds)}')
        given = np.not_equal(seeds, None)
        return np.where(given, seeds, 0).astype(np.int64), given

    def _watched(self, names) -> list[str]:
        """Info names of the ``variation`` reset option.

        ``'all'`` and a group such as ``'door'`` name their leaves.
        """
        if self.record.leaves:
            leaves = list(self.record.leaves)
        elif self.record.colors:
            leaves = self._color_leaves()
        else:
            leaves = list(self.env.variation_names)
        out = []
        for name in names:
            if name == 'all':
                out += leaves
            elif name in leaves:
                out.append(name)
            else:
                group = [k for k in leaves if k.startswith(name + '.')]
                out += group or [name]
        return list(dict.fromkeys(out))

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
        for name, value in self._swm.items():
            out[name] = torch.as_tensor(value.copy())
        return out

    def _frames(self, key: str, frames: torch.Tensor):
        """Info values of ``(n, H, W, 3)`` uint8 frames for ``key``."""
        shape = self.image_shape
        if shape is not None and tuple(frames.shape[1:3]) != shape:
            frames = self._resize(frames)
        transform = self._transforms[key]
        if transform is None:
            return frames.cpu().numpy()
        return self._transform(key, transform, frames)

    def _resize(self, frames: torch.Tensor) -> torch.Tensor:
        from torchvision.transforms.v2 import InterpolationMode
        from torchvision.transforms.v2.functional import resize

        resample = 2 if self._resample is None else self._resample
        if resample not in _INTERPOLATION:
            raise ValueError(
                f'{self.spec.id}: image_resample must be nearest, bilinear '
                'or bicubic when frames are resized'
            )
        mode = InterpolationMode(_INTERPOLATION[resample])
        chw = frames.permute(0, 3, 1, 2)
        chw = resize(chw, list(self.image_shape), mode, antialias=True)
        return chw.permute(0, 2, 3, 1)

    def _transform(self, key, transform, frames: torch.Tensor):
        if self._batched[key]:
            batch = frames.permute(0, 3, 1, 2).contiguous()
            try:
                out = transform(batch)
            except Exception:
                out = None
            if torch.is_tensor(out) and out.shape[:1] == batch.shape[:1]:
                return out.cpu()
            self._batched[key] = False
        from PIL import Image

        return torch.stack(
            [
                torch.as_tensor(np.asarray(transform(Image.fromarray(f))))
                for f in frames.cpu().numpy()
            ]
        )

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
            for k, v in images.items():
                if torch.is_tensor(v):
                    infos[k] = torch.empty((b, 1, *v.shape[1:]), dtype=v.dtype)
                else:
                    infos[k] = np.empty((b, 1, *v.shape[1:]), v.dtype)
            infos['env_name'] = [[self.env_name] for _ in range(b)]
            self._infos = infos
        for k, v in cols.items():
            if k in self._infos:
                self._infos[k][idx, 0] = v[idx]
        rows = torch.as_tensor(idx)
        for k, v in images.items():
            if k not in self._infos:
                continue
            if torch.is_tensor(self._infos[k]):
                self._infos[k][rows, 0] = torch.as_tensor(v)
            else:
                self._infos[k][idx, 0] = v
