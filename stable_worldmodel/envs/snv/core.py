"""Record, Adapter and VariationMap: how an ``swm/*`` id maps to stable-envs.

A :class:`Record` declares what is fixed for an id: the stable-envs class,
the observation, the info columns and the state names. Its
:class:`Adapter` holds what changes with the constructor arguments and the
reset options: the stable-envs class and arguments, the variation leaves
(a :class:`VariationMap`), the reset options, the info columns and the
``gym.make`` info. :class:`stable_worldmodel.world.snv_pool.SnvPool` calls
the adapter and holds the generic parts.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

if TYPE_CHECKING:
    from stable_worldmodel.world.snv_pool import SnvPool

NO_DATASET_MAPPING = (
    'dataset-driven evaluation on stable-envs is not mapped for this id'
)
"""Text of the error that ``evaluate(dataset=...)`` raises for an id
without a dataset mapping."""


@dataclass(frozen=True)
class Config:
    """What an adapter makes of the SWM constructor arguments.

    Attributes:
        cls: stable-envs class name, as ``stable_envs.make`` takes it.
        kwargs: stable-envs constructor arguments, without ``num_envs``.
            ``device`` and ``size`` are set by the pool unless they are here.
        record: The record of the id for these arguments, such as a record
            with another observation space for another task.
        init_value: ``{SWM leaf: value}`` defaults of variation leaves.
        frame_size: Size, or ``(H, W)``, of the frames that ``render()`` of
            a ``gym.make`` env returns, or None for ``record.render_size``.
        frames: Whether the info columns need the frame of every step,
            such as a pixel observation.
    """

    cls: str
    kwargs: dict
    record: Record
    init_value: dict = field(default_factory=dict)
    frame_size: int | tuple[int, int] | None = None
    frames: bool = False


def frame_shape(size: int | Sequence[int]) -> tuple[int, int]:
    """``(H, W)`` of a frame size: one int for a square frame, or
    ``(H, W)``."""
    if isinstance(size, int | np.integer):
        return int(size), int(size)
    height, width = size
    return int(height), int(width)


@dataclass(frozen=True)
class Leaf:
    """One SWM variation leaf.

    Attributes:
        space: SWM space of the leaf, or None for the space of the
            stable-envs leaf ``path``.
        path: stable-envs leaf, or leaves, that take the value, or None if
            the leaf changes nothing in stable-envs.
        held: Whether SWM draws the leaf. stable-envs draws the leaves that
            it has; SWM draws only the leaves that stable-envs does not
            have, and passes their values to ``path`` at each reset.
        to_snv: Callable that maps SWM values, ``(*shape)`` or
            ``(num_envs, *shape)``, to the values of ``path``; None passes
            them as they are.
        read: How the value of each env is read after a reset. None reads
            the stable-envs leaf ``path`` (SWM-held leaves read their own
            value). A string reads that state name; ``'variation:<path>'``
            reads the installed stable-envs leaf ``<path>``. A callable
            takes the state router and returns a ``(num_envs, ...)`` value.
        pinned: Whether every reset that neither draws nor sets the leaf
            passes its default to stable-envs. A leaf with an
            ``init_value`` is pinned too.
    """

    space: Any = None
    path: str | tuple[str, ...] | None = None
    held: bool = False
    to_snv: Callable | None = None
    read: str | Callable | None = None
    pinned: bool = False

    @property
    def paths(self) -> tuple[str, ...]:
        """The stable-envs leaves of ``path``."""
        if self.path is None:
            return ()
        return (self.path,) if isinstance(self.path, str) else self.path


def _swm_space(node, init=None, dtype=None):
    """SWM space of a stable-envs or Gymnasium leaf space; ``dtype``
    replaces the dtype of a Box."""
    from stable_worldmodel import spaces as swm_spaces

    init = getattr(node, 'init_value', None) if init is None else init
    if hasattr(node, 'n'):
        start = int(getattr(node, 'start', 0))
        value = None if init is None else int(np.asarray(init).reshape(-1)[0])
        return swm_spaces.Discrete(int(node.n), start=start, init_value=value)
    if hasattr(node, 'nvec'):
        return swm_spaces.MultiDiscrete(
            np.asarray(node.nvec),
            start=np.asarray(getattr(node, 'start', 0)),
            init_value=None if init is None else np.asarray(init),
        )
    dtype = np.dtype(node.dtype if dtype is None else dtype)
    shape = tuple(node.shape)
    value = None if init is None else np.asarray(init, dtype).reshape(shape)
    return swm_spaces.Box(
        low=np.asarray(node.low, dtype),
        high=np.asarray(node.high, dtype),
        shape=shape,
        dtype=dtype,
        init_value=value,
    )


def _walk(space, path: str):
    node = space
    for part in path.split('.'):
        node = node[part]
    return node


def _tree(leaves: Mapping[str, Any]):
    """SWM ``spaces.Dict`` of ``{dotted name: space}``, nested by name."""
    from stable_worldmodel import spaces as swm_spaces

    root: dict = {}
    for name, space in leaves.items():
        *parents, last = name.split('.')
        level = root
        for part in parents:
            level = level.setdefault(part, {})
        level[last] = space

    def build(level):
        return swm_spaces.Dict(
            {
                k: build(v) if isinstance(v, dict) else v
                for k, v in level.items()
            }
        )

    return build(root)


def _value_shape(space) -> tuple[int, ...]:
    return () if hasattr(space, 'n') else tuple(space.shape)


def _value_dtype(space) -> np.dtype:
    return np.dtype(np.int64 if hasattr(space, 'n') else space.dtype)


def _size(space) -> int:
    if hasattr(space, 'n'):
        return 1
    if hasattr(space, 'nvec'):
        return int(np.asarray(space.nvec).size)
    return int(np.prod(space.shape, dtype=np.int64))


def _from_uniform(space, u: np.ndarray) -> np.ndarray:
    """Values of an SWM leaf space from ``(n, size)`` uniforms in [0, 1)."""
    n = len(u)
    if hasattr(space, 'n'):
        start, count = int(getattr(space, 'start', 0)), int(space.n)
        k = np.minimum((u[:, 0] * count).astype(np.int64), count - 1)
        return start + k
    if hasattr(space, 'nvec'):
        nvec = np.asarray(space.nvec)
        start = np.asarray(getattr(space, 'start', 0))
        u = u.reshape(n, *nvec.shape)
        return start + np.minimum((u * nvec).astype(np.int64), nvec - 1)
    dtype = np.dtype(space.dtype)
    u = u.reshape(n, *space.shape)
    low = np.asarray(space.low, np.float64)
    high = np.asarray(space.high, np.float64)
    if dtype.kind in 'iu':
        k = np.floor(u * (high - low + 1))
        return np.minimum(low + k, high).astype(dtype)
    return (low + u * (high - low)).astype(dtype)


_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def _mix(x: np.ndarray) -> np.ndarray:
    """The splitmix64 finalizer of uint64 values."""
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _seeded_bits(seeds, tag: int, count: int) -> np.ndarray:
    """``(n, count)`` uint64 hash values of ``(seed, tag, k)``; a row's
    values depend only on its seed, so they are the same in any batch."""
    seeds = np.asarray(seeds, np.int64).astype(np.uint64)
    key = _mix(_mix(seeds + _GOLDEN) ^ np.uint64(tag & (2**64 - 1)))
    k = np.arange(1, count + 1, dtype=np.uint64)
    return _mix(key[:, None] + k[None] * _GOLDEN)


def _seeded_uniforms(seeds, tag: int, count: int) -> np.ndarray:
    """``(n, count)`` uniforms in [0, 1) of ``(seed, tag, k)``."""
    bits = _seeded_bits(seeds, tag, count) >> np.uint64(11)
    return bits.astype(np.float64) * 2.0**-53


def _contains(space, values: np.ndarray) -> bool:
    if hasattr(space, 'n'):
        start = int(getattr(space, 'start', 0))
        return bool(((values >= start) & (values < start + space.n)).all())
    if hasattr(space, 'nvec'):
        return all(space.contains(v) for v in values)
    low = np.asarray(space.low, space.dtype)
    high = np.asarray(space.high, space.dtype)
    return bool(((values >= low) & (values <= high)).all())


def per_row(value, rows: np.ndarray, shape: tuple, dtype) -> np.ndarray:
    """``(num_envs, *shape)`` values of one value or one value per env."""
    b = len(rows)
    value = np.asarray(value, dtype)
    if value.shape == shape:
        return np.broadcast_to(value, (b, *shape)).copy()
    if value.shape == (b, *shape):
        return value.copy()
    raise ValueError(
        f'expected a value of shape {shape} or {(b, *shape)}, got '
        f'{value.shape}'
    )


def flat_cat(*parts: torch.Tensor) -> torch.Tensor:
    """``(num_envs, k)`` concatenation of ``(num_envs, ...)`` values, each
    flattened after the first dimension."""
    return torch.cat([p.reshape(p.shape[0], -1) for p in parts], dim=-1)


def first_column(row: Mapping, *keys: str, dtype=np.float32) -> np.ndarray:
    """The value of the first of ``keys`` that a dataset row has.

    Raises:
        KeyError: If the row has none of ``keys``.
    """
    for key in keys:
        if key in row:
            return np.asarray(row[key], dtype)
    raise KeyError(f'the dataset row has none of the columns {list(keys)}')


def swm_box(low, high, init_value, shape=None, dtype=np.float32):
    """SWM ``spaces.Box`` leaf with an ``init_value``."""
    from stable_worldmodel import spaces as swm_spaces

    return swm_spaces.Box(
        low=low,
        high=high,
        shape=shape,
        dtype=dtype,
        init_value=np.asarray(init_value, dtype),
    )


SET_STATE = ('_set_state', '_set_goal_state')
"""The SWM env methods that set the start and the goal state of an env."""


def refused(name: str, use: str = 'reset with options instead') -> Callable:
    """:attr:`Adapter.legacy` entry of an old env method that these envs do
    not support. A call raises ``NotImplementedError``; ``use`` says what
    to do instead."""

    def access(pool, index):
        def call(*args, **kwargs):
            raise NotImplementedError(
                f'{name}: envs that run on stable-envs do not support this '
                f'call; {use}'
            )

        return call

    return access


def _reshaper(shape: tuple[int, ...], swm_ndim: int) -> Callable:
    """``to_snv`` that gives SWM values the shape of the stable-envs leaf."""

    def to_snv(value):
        value = np.asarray(value)
        lead = value.shape[: value.ndim - swm_ndim]
        return value.reshape(*lead, *shape)

    return to_snv


def _takes_group_names(env) -> bool:
    """Whether the stable-envs class draws a group name of the
    ``variation`` option under the group's rules (the navigation classes),
    not as the group's leaves one by one."""
    return hasattr(type(env), '_rule_reads')


class VariationMap:
    """The SWM variation leaves of an id and how they reach stable-envs.

    ``variation_space`` is the SWM ``spaces.Dict`` of the leaves. A reset
    maps the SWM ``variation`` and ``variation_values`` options: the names
    of the leaves that stable-envs has go to stable-envs, which draws them;
    SWM draws its held leaves with one seeded generator per row seed and
    leaf, and passes the values of held leaves that have a ``path``.

    ``'all'`` and group names reach stable-envs as group names when the
    class draws a group under its rules: ``'all'`` when the map has every
    stable-envs leaf (the others keep their installed values), and each
    stable-envs group whose leaves the SWM name covers. Other names become
    the stable-envs leaves of their SWM leaves.

    A given ``variation_values`` value is checked in the SWM dtype and
    reaches stable-envs at its own precision, so a float64 value stays
    float64.

    Args:
        leaves: ``{SWM leaf: Leaf}``.
        default: SWM leaves that a reset without the ``variation`` option
            draws, or None: stable-envs then draws its own default leaves
            (its sampled reset leaves), and the held leaves take their
            defaults. Give ``default`` when stable-envs also draws other
            leaves by default, so that ``init_value`` skips them.
    """

    def __init__(
        self,
        leaves: Mapping[str, Leaf] | None = None,
        default: Sequence[str] | None = None,
    ):
        self._spec: dict[str, Leaf] = dict(leaves or {})
        self.default = None if default is None else tuple(default)
        self.leaves: dict[str, Leaf] = {}
        self._space = None
        self._held: dict[str, np.ndarray] = {}
        self._pins: dict[str, Any] = {}
        self._layout: dict[str, tuple] = {}
        self._snv_layout: dict[str, tuple] = {}
        self._universe: tuple[str, ...] = ()
        self._reset_defaults: dict[str, np.ndarray] = {}
        self._drawn_by_default: frozenset[str] = frozenset()
        self._groups = False
        self._env = None
        self._rng = np.random.default_rng()

    def __or__(self, other: VariationMap) -> VariationMap:
        return _Union(self, other)

    def expand_spec(self, env) -> dict[str, Leaf]:
        """``{SWM leaf: Leaf}`` of this map for the stable-envs ``env``."""
        return dict(self._spec)

    def bind(self, env, rng: np.random.Generator | None = None) -> None:
        """Resolve the leaves against the stable-envs ``env``."""
        self._rng = rng if rng is not None else self._rng
        self._env = env
        b = env.num_envs
        offsets = {p: (o, w) for p, o, w in env.variation_space.flat_layout()}
        self._snv_layout = {
            p: (o, w, tuple(_walk(env.variation_space, p).shape))
            for p, (o, w) in offsets.items()
        }
        defaults = {leaf.path: leaf for leaf in env.reset_leaves}
        self._reset_defaults = {
            p: np.asarray(leaf.default, leaf.dtype)
            for p, leaf in defaults.items()
        }
        self._drawn_by_default = frozenset(
            leaf.path for leaf in env.reset_leaves if leaf.sampled
        )
        self._universe = (*offsets, *(p for p in defaults if p not in offsets))
        self._groups = _takes_group_names(env)
        self.leaves = {}
        spaces = {}
        for name, leaf in self.expand_spec(env).items():
            space = leaf.space
            if space is None:
                (path,) = leaf.paths
                space = _default_space(env, path)
            if leaf.read is None and not leaf.held and leaf.paths:
                path = leaf.paths[0]
                if path in defaults:
                    leaf = replace(leaf, read=path)
                elif path in offsets:
                    self._layout[name] = (*offsets[path], _value_shape(space))
            if (
                leaf.read is None
                and not leaf.held
                and name not in self._layout
            ):
                raise ValueError(
                    f'variation leaf {name!r} needs a read: it is not one '
                    'stable-envs leaf'
                )
            if leaf.to_snv is None and len(leaf.paths) == 1:
                target = self._snv_shape(leaf.paths[0])
                shape = _value_shape(space)
                if (
                    target is not None
                    and target != shape
                    and np.prod(target) == np.prod(shape)
                ):
                    leaf = replace(leaf, to_snv=_reshaper(target, len(shape)))
            self.leaves[name] = leaf
            spaces[name] = space
            if leaf.held:
                default = np.asarray(space.init_value, _value_dtype(space))
                self._held[name] = np.broadcast_to(
                    default, (b, *_value_shape(space))
                ).copy()
            elif leaf.pinned:
                self._pins[name] = space.init_value
        self._space = _tree(spaces)

    def _snv_shape(self, path: str) -> tuple[int, ...] | None:
        if path in self._snv_layout:
            return self._snv_layout[path][2]
        if path in self._reset_defaults:
            return self._reset_defaults[path].shape
        return None

    @property
    def space(self):
        """The SWM ``spaces.Dict`` of the leaves."""
        return self._space

    def names(self) -> list[str]:
        """SWM leaf names, in order."""
        return list(self.leaves)

    def expand(self, names) -> list[str]:
        """SWM leaves of ``names``: ``'all'``, groups and leaves.

        Raises:
            ValueError: If a name is not a leaf or a group.
        """
        if not isinstance(names, list | tuple):
            raise ValueError(
                'the variation option must be a list or tuple of names'
            )
        out = []
        for name in names:
            if name == 'all':
                out += self.names()
            elif name in self.leaves:
                out.append(name)
            else:
                group = [k for k in self.leaves if k.startswith(name + '.')]
                if not group:
                    raise ValueError(f'no variation leaf or group {name!r}')
                out += group
        return list(dict.fromkeys(out))

    def leaf_space(self, name: str):
        """SWM space of one leaf."""
        return _walk(self._space, name)

    def set_init_value(self, values: Mapping[str, Any]) -> None:
        """Set the defaults of SWM leaves (the ``init_value`` argument).

        Each reset that neither draws nor sets a leaf passes its default to
        stable-envs. The value of the SWM leaf space follows its new
        ``init_value``.

        Raises:
            ValueError: If a name is not a leaf, or a value is out of its
                leaf's space.
        """
        for name, raw in values.items():
            if name not in self.leaves:
                raise ValueError(f'init_value: no variation leaf {name!r}')
            leaf, space = self.leaves[name], self.leaf_space(name)
            value = np.asarray(raw, _value_dtype(space))
            value = value.reshape(_value_shape(space))
            if not _contains(space, value[None]):
                raise ValueError(
                    f'init_value: {name}={value.tolist()} is out of its space'
                )
            space.set_init_value(value.item() if value.ndim == 0 else value)
            space.reset()
            if leaf.held:
                self._held[name][:] = value
            else:
                raw = np.asarray(raw)
                self._pins[name] = raw.reshape(_value_shape(space))

    @staticmethod
    def _snv(leaf: Leaf, value):
        return value if leaf.to_snv is None else leaf.to_snv(value)

    def options(
        self, options: Mapping, rows: np.ndarray, seeds, given
    ) -> tuple[dict, dict]:
        """stable-envs reset options of the SWM ``options``.

        Args:
            options: Reset options with SWM leaf names.
            rows: ``(num_envs,)`` bool mask of the envs that reset.
            seeds: ``(num_envs,)`` int64 seed of each env.
            given: ``(num_envs,)`` bool, whether an env has a seed.

        Returns:
            The stable-envs options, and the held values to keep once the
            reset succeeds (pass them to :meth:`commit`).

        Raises:
            ValueError: If a name is not a leaf or a group, or a value is
                out of its leaf's space.
        """
        out = dict(options)
        names = out.pop('variation', None)
        values = dict(out.pop('variation_values', None) or {})
        request = names if names is not None else self.default
        listed = request is not None
        if listed:
            sampled = self.expand(request)
        else:
            sampled = [
                name
                for name, leaf in self.leaves.items()
                if not leaf.held
                and leaf.paths
                and set(leaf.paths) <= self._drawn_by_default
            ]
        unknown = sorted(set(values) - set(self.leaves))
        if unknown:
            raise ValueError(f'no variation leaves {unknown}')
        idx = np.flatnonzero(rows)
        snv_values, pending = {}, {}
        for name, leaf in self.leaves.items():
            space = self.leaf_space(name)
            shape, dtype = _value_shape(space), _value_dtype(space)
            if leaf.held:
                new = self._held[name].copy()
                new[idx] = np.asarray(space.init_value, dtype)
                if name in sampled:
                    new[idx] = self._sample(name, space, idx, seeds, given)
                if name in values:
                    new[idx] = per_row(values[name], rows, shape, dtype)[idx]
                value = check = new
                pending[name] = new
            elif name in values:
                value = np.asarray(values[name])
                check = value.astype(dtype)
            elif name in self._pins and name not in sampled:
                value = np.asarray(self._pins[name])
                check = value.astype(dtype)
            else:
                continue
            check = check[idx] if check.ndim > len(shape) else check[None]
            if not _contains(space, check):
                raise ValueError(
                    f'{name} values {check.tolist()} are out of the '
                    'variation space'
                )
            for path in leaf.paths:
                snv_values[path] = self._snv(leaf, value)
        if listed:
            snv_names, kept = self._snv_names(request)
            out['variation'] = snv_names
            for path, value in kept.items():
                snv_values.setdefault(path, value)
        if snv_values:
            out['variation_values'] = snv_values
        return out, pending

    def _snv_names(self, request) -> tuple[list[str], dict]:
        """stable-envs names of ``request``, and ``{leaf: installed value}``
        of the leaves that ``'all'`` names but the map does not have."""
        out, kept = [], {}
        for name in request:
            paths = [
                p
                for leaf_name in self.expand([name])
                if not self.leaves[leaf_name].held
                for p in self.leaves[leaf_name].paths
            ]
            if not self._groups or name in self.leaves:
                out += paths
            elif name == 'all':
                out.append('all')
                missing = [p for p in self._universe if p not in set(paths)]
                kept.update(self._installed(missing))
            else:
                out += self._group_names(paths)
        names = list(dict.fromkeys(out))
        if 'all' in names:
            return ['all'], kept
        groups = {n for n in names if n not in self._universe}
        names = [
            n for n in names if n in groups or n.split('.')[0] not in groups
        ]
        return names, kept

    def _group_names(self, paths: list[str]) -> list[str]:
        """``paths``, with each stable-envs group whose leaves are all in
        ``paths`` given by its name."""
        have = set(paths)
        groups: dict[str, list[str]] = {}
        for p in self._universe:
            groups.setdefault(p.split('.')[0], []).append(p)
        full = {g for g, members in groups.items() if set(members) <= have}
        out = []
        for p in paths:
            group = p.split('.')[0]
            out.append(group if group in full else p)
        return list(dict.fromkeys(out))

    def installed_leaf(self, path: str, rows=None):
        """``(num_envs, ...)`` values of the stable-envs variation leaf
        ``path`` in ``rows``, by default the installed variation.

        Raises:
            KeyError: If the class has no such variation leaf.
        """
        if path not in self._snv_layout:
            raise KeyError(
                f'{type(self._env).__name__} has no variation leaf {path!r}'
            )
        if rows is None:
            rows = self._env.get_variation()
        offset, width, shape = self._snv_layout[path]
        return rows[:, offset : offset + width].reshape(-1, *shape)

    def _installed(self, paths) -> dict[str, np.ndarray]:
        """``{stable-envs leaf: (num_envs, ...) value}`` of the installed
        variation, and the defaults of reset leaves."""
        out = {}
        rows = None
        for path in paths:
            if path in self._snv_layout:
                if rows is None:
                    rows = self._env.get_variation().detach().cpu().numpy()
                node = _walk(self._env.variation_space, path)
                dtype = np.int64 if hasattr(node, 'n') else node.dtype
                out[path] = self.installed_leaf(path, rows).astype(dtype)
            elif path in self._reset_defaults:
                out[path] = self._reset_defaults[path]
        return out

    def _sample(self, name, space, idx, seeds, given) -> np.ndarray:
        """Draws of one held leaf for the rows ``idx``; a seeded row draws
        from a hash of its seed and the leaf name."""
        size = _size(space)
        u = np.empty((len(idx), size))
        seeded = given[idx]
        u[~seeded] = self._rng.random((int((~seeded).sum()), size))
        tag = zlib.crc32(name.encode())
        u[seeded] = _seeded_uniforms(seeds[idx[seeded]], tag, size)
        return _from_uniform(space, u)

    def commit(self, pending: Mapping[str, np.ndarray]) -> None:
        """Keep the held values of a reset that succeeded."""
        self._held.update(pending)

    def read(self, state, variation: torch.Tensor) -> dict[str, Any]:
        """``{SWM leaf: (num_envs, ...)}`` values of every env.

        Args:
            state: State router of the pool.
            variation: ``env.get_variation()``.
        """
        out = {}
        for name, leaf in self.leaves.items():
            if leaf.held:
                out[name] = self._held[name].copy()
            elif callable(leaf.read):
                out[name] = leaf.read(state)
            elif isinstance(leaf.read, str):
                out[name] = state[leaf.read]
            else:
                offset, width, shape = self._layout[name]
                value = variation[:, offset : offset + width]
                out[name] = value.reshape(-1, *shape)
        return out


def _default_space(env, path: str, dtype=None):
    """SWM space of the stable-envs variation or reset leaf ``path``."""
    if path in env.variation_names:
        return _swm_space(_walk(env.variation_space, path), dtype=dtype)
    for leaf in env.reset_leaves:
        if leaf.path == path:
            tree = env.reset_tree_factory() if env.reset_tree_factory else None
            return _reset_space(leaf, tree, dtype)
    raise ValueError(f'{type(env).__name__} has no variation leaf {path!r}')


def _reset_space(leaf, tree, dtype=None):
    """SWM space of a stable-envs reset leaf; ``dtype`` replaces its
    dtype."""
    from stable_worldmodel import spaces as swm_spaces

    dtype = np.dtype(leaf.dtype if dtype is None else dtype)
    default = np.asarray(leaf.default, dtype)
    low, high = -np.inf, np.inf
    if tree is not None:
        try:
            node = _walk(tree, leaf.path)
        except (KeyError, TypeError):
            node = None
        if node is not None and hasattr(node, 'low'):
            low = np.asarray(node.low, dtype)
            high = np.asarray(node.high, dtype)
    return swm_spaces.Box(
        low=low,
        high=high,
        shape=default.shape,
        dtype=dtype,
        init_value=default,
    )


class Native(VariationMap):
    """The stable-envs variation leaves, with their stable-envs names.

    The reset leaves of stable-envs, such as ``agent.position``, are
    leaves too, as in the SWM envs.

    Args:
        exclude: stable-envs leaves that the SWM env did not have.
        groups: If given, only the leaves of these groups, such as
            ``('physics',)``.
        default: As :class:`VariationMap`.
        spaces: ``{leaf: SWM space}`` that replace the spaces of these
            leaves, such as a 0-d space for a ``(1,)`` stable-envs leaf.
            Values reach stable-envs in the shape of its leaf.
        dtype: If given, the dtype of every Box leaf without a ``spaces``
            entry, such as float64.
    """

    def __init__(
        self,
        exclude: Sequence[str] = (),
        groups: Sequence[str] | None = None,
        default: Sequence[str] | None = None,
        spaces: Mapping[str, Any] | None = None,
        dtype=None,
    ):
        super().__init__(default=default)
        self.exclude = frozenset(exclude)
        self.groups = None if groups is None else tuple(groups)
        self.spaces = dict(spaces or {})
        self.dtype = dtype

    def expand_spec(self, env) -> dict[str, Leaf]:
        paths = [
            *env.variation_names,
            *(leaf.path for leaf in env.reset_leaves),
        ]
        if self.groups is not None:
            paths = [p for p in paths if p.split('.')[0] in self.groups]
        return {
            p: Leaf(path=p, space=_space_of(env, p, self.spaces, self.dtype))
            for p in paths
            if p not in self.exclude
        }


def _space_of(env, path, spaces, dtype, name=None):
    """The SWM space of a leaf: its ``spaces`` entry, the stable-envs space
    in ``dtype``, or None for the stable-envs space."""
    name = path if name is None else name
    if name in spaces:
        return spaces[name]
    if dtype is None:
        return None
    node = None
    if path in env.variation_names:
        node = _walk(env.variation_space, path)
    if node is not None and hasattr(node, 'n'):
        return None
    return _default_space(env, path, dtype)


class Renamed(VariationMap):
    """stable-envs leaves under SWM names.

    Args:
        names: ``{SWM leaf: stable-envs leaf}``.
        pinned: SWM leaves that every reset that neither draws nor sets
            them passes at their default.
        default: As :class:`VariationMap`.
        spaces: ``{SWM leaf: SWM space}`` that replace the spaces of these
            leaves; values reach stable-envs in the shape of its leaf.
        dtype: If given, the dtype of every Box leaf without a ``spaces``
            entry.
    """

    def __init__(
        self,
        names: Mapping[str, str],
        pinned: Sequence[str] = (),
        default: Sequence[str] | None = None,
        spaces: Mapping[str, Any] | None = None,
        dtype=None,
    ):
        super().__init__(
            {
                k: Leaf(path=v, pinned=k in set(pinned))
                for k, v in names.items()
            },
            default=default,
        )
        self.spaces = dict(spaces or {})
        self.dtype = dtype

    def expand_spec(self, env) -> dict[str, Leaf]:
        return {
            name: replace(
                leaf,
                space=_space_of(env, leaf.path, self.spaces, self.dtype, name),
            )
            for name, leaf in self._spec.items()
        }


class SwmHeld(VariationMap):
    """SWM leaves that stable-envs does not have; SWM draws them.

    Args:
        leaves: ``{SWM leaf: Leaf}``; each leaf has a ``space``. A leaf with
            a ``path`` passes its value to those stable-envs leaves at each
            reset.
        default: As :class:`VariationMap`.
    """

    def __init__(
        self,
        leaves: Mapping[str, Leaf],
        default: Sequence[str] | None = None,
    ):
        for name, leaf in leaves.items():
            if leaf.space is None:
                raise ValueError(f'SwmHeld leaf {name!r} needs a space')
        super().__init__(
            {k: replace(v, held=True) for k, v in leaves.items()},
            default=default,
        )


class _Union(VariationMap):
    """The leaves of two maps; the first map's ``default`` wins."""

    def __init__(self, first: VariationMap, second: VariationMap):
        default = first.default
        if default is None:
            default = second.default
        super().__init__(default=default)
        self.parts = (first, second)

    def expand_spec(self, env) -> dict[str, Leaf]:
        out = {}
        for part in self.parts:
            out.update(part.expand_spec(env))
        return out


class Adapter:
    """How the pool of one id maps SWM settings to stable-envs.

    The pool makes one adapter, calls :meth:`configure` before it makes the
    stable-envs environment, and :meth:`bind` after. The default methods
    pass the SWM settings as they are.

    Attributes:
        record: The record of the id.
        variation: The :class:`VariationMap` of the id.
        legacy: ``{name: callable(pool, index)}`` of the deprecated
            ``pool.envs[i].unwrapped`` names that are not state names.
            :func:`refused` makes the entry of an old method that these
            envs do not support.
        source_columns: Whether each key of ``env.source_info`` is an info
            column.
        exposed: Names of adapter methods that ``env.unwrapped`` of a
            ``gym.make`` env and ``pool.envs[i].unwrapped`` give, such as
            Fetch's ``compute_reward``.
        dataset_callables: Methods of the ``callables`` of
            ``evaluate(dataset=...)`` that :meth:`dataset_options` does. The
            pool warns once about the other methods: ``evaluate`` does not
            call them on these ids.
    """

    legacy: Mapping[str, Callable[[SnvPool, int], Any]] = {}
    source_columns = False
    exposed: tuple[str, ...] = ()
    dataset_callables: frozenset[str] = frozenset()

    def __init__(self, record: Record):
        self.record = record
        self.variation: VariationMap = self.make_variation()
        self.pool: SnvPool | None = None

    def make_variation(self) -> VariationMap:
        """The variation map of the id; stable-envs leaves by default."""
        return Native()

    def configure(self, kwargs: Mapping[str, Any]) -> Config:
        """Map SWM constructor arguments to stable-envs.

        It can also replace :attr:`variation`, for example when the leaves
        depend on the stable-envs class that the arguments choose.

        Raises:
            NotImplementedError: If ``render_mode`` is not ``'rgb_array'``.
        """
        kwargs = dict(kwargs)
        render_mode = kwargs.pop('render_mode', None)
        if render_mode not in (None, 'rgb_array'):
            raise NotImplementedError(
                f'{self.record.cls} on stable-envs renders only rgb_array'
            )
        init_value = dict(kwargs.pop('init_value', None) or {})
        return Config(
            cls=self.record.cls,
            kwargs=kwargs,
            record=self.record,
            init_value=init_value,
        )

    def bind(self, pool: SnvPool) -> None:
        """Attach the pool, once its stable-envs environment exists."""
        self.pool = pool
        self.variation.bind(pool.env, pool._rng)

    def reset_options(self, options: dict, rows: np.ndarray, state) -> dict:
        """stable-envs reset options of the SWM ``options``.

        ``variation`` and ``variation_values`` go through the variation map
        after this call. A value given for each env is a ``(num_envs,
        ...)`` array, and a dict given for each env is a list of one dict
        per env (see :meth:`SnvPool.reset`).

        Args:
            options: The SWM reset options.
            rows: ``(num_envs,)`` bool mask of the envs that reset.
            state: State router of the State before the reset, or None at
                the first reset.
        """
        return options

    def after_reset(self, state, options: Mapping, rows: np.ndarray):
        """The State after a reset; it can change the reset rows.

        If the returned State is not ``state``, the pool writes its
        ``rows`` into the env with ``env.set_state``, so the frames and the
        next step start from it.

        Args:
            state: The State that ``env.reset`` returned.
            options: The SWM reset options.
            rows: ``(num_envs,)`` bool mask of the envs that reset.
        """
        return state

    def columns(
        self,
        state,
        out,
        source: Callable[[], Any],
        rows: np.ndarray,
    ) -> dict[str, Any]:
        """The info columns that come from the env.

        A value is ``(num_envs, ...)``. After a reset of some envs (``out``
        None), an array or tensor value can also hold the reset rows only,
        ``(rows.sum(), ...)``: the pool puts them into the last value of
        the column. Values can be tensors on the env device; the pool moves
        them to the host in one transfer. The state router reads the last
        value of each column by its name.

        Args:
            state: State router of the pool.
            out: The stable-envs step output, or None after a reset.
            source: Returns ``env.source_info`` of the current State; the
                pool computes it once per State.
            rows: ``(num_envs,)`` bool mask of the envs that this reset or
                step updates.
        """
        names = (*self.record.observation, *self.record.info)
        cols = {}
        if self.source_columns:
            info = source()
            cols = dict(info)
        for k in names:
            if k not in cols:
                cols[k] = state[k]
        return cols

    def gym_info(
        self, info: dict, phase: str, source: Callable[[], Any]
    ) -> dict:
        """The info of a ``gym.make`` env.

        Args:
            info: Info of env 0 from the info columns: Python scalars for
                0-d values, NumPy arrays, and strings.
            phase: ``'reset'`` or ``'step'``.
            source: As in :meth:`columns`.
        """
        return info

    def dataset_options(
        self,
        init_row: dict,
        goal_row: dict,
        callables: Sequence[Mapping] | None = None,
    ) -> dict:
        """Reset options that start an env at a dataset row.

        Args:
            init_row: ``{column: value}`` at the start step of the episode.
            goal_row: ``{'goal_<column>': value}`` at the goal step, and
                ``'goal'`` for the frame.
            callables: The ``callables`` of ``evaluate``, or None. The
                mapping can check them; :attr:`dataset_callables` names the
                methods that it does.

        Raises:
            NotImplementedError: If the id has no dataset mapping.
        """
        raise NotImplementedError(f'{self.record_id()}: {NO_DATASET_MAPPING}')

    def record_id(self) -> str:
        if self.pool is not None:
            return self.pool.spec.id
        return self.record.cls


@dataclass(frozen=True)
class Record:
    """What is fixed for one ``swm/*`` id that runs on stable-envs.

    Attributes:
        cls: Default stable-envs class name; the adapter can choose another
            one from the constructor arguments.
        env_name: Value of the ``env_name`` info column, or None if the
            SWM env had no such column.
        observation_space: Space of the observation of one env.
        observation: Info columns that make the observation, in order. One
            name ``'observation'`` gives an array observation; other names
            give a dict observation.
        info: Other info columns from the state.
        names: State router names that are not State fields or variation
            leaves. A string is a dotted alias, a callable takes the router
            and returns a ``(num_envs, ...)`` value, and any other value is
            a constant. ``Adapter.configure`` can return a record with other
            names.
        goal: Whether the ``goal`` info column holds the goal frame.
        render_size: Size of the frames that the SWM env drew, or
            ``(H, W)`` for frames that are not square.
        action_dtype: dtype of a continuous action space, or None for the
            dtype of the stable-envs action. The action space is discrete
            when the stable-envs action dtype is not floating.
        action_space: Action space of one env, or None to build it from
            the stable-envs action.
        adapter: The :class:`Adapter` class of the id.
    """

    cls: str
    env_name: str | None
    observation_space: gym.Space
    observation: tuple[str, ...]
    info: tuple[str, ...] = ()
    names: Mapping[str, Any] = field(default_factory=dict)
    goal: bool = False
    render_size: int | tuple[int, int] = 224
    action_dtype: Any = None
    action_space: gym.Space | None = None
    adapter: type[Adapter] = Adapter


__all__ = [
    'NO_DATASET_MAPPING',
    'Adapter',
    'Config',
    'Leaf',
    'Native',
    'Record',
    'Renamed',
    'SET_STATE',
    'SwmHeld',
    'VariationMap',
    'first_column',
    'flat_cat',
    'frame_shape',
    'per_row',
    'refused',
    'swm_box',
]
