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

W8 = (
    'dataset-driven evaluation on stable-envs is not mapped for this id '
    'yet (stable-worldmodel W8)'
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
        frame_size: Size of the frames that ``render()`` of a ``gym.make``
            env returns, or None for ``record.render_size``.
        frames: Whether the info columns need the frame of every step,
            such as a pixel observation.
    """

    cls: str
    kwargs: dict
    record: Record
    init_value: dict = field(default_factory=dict)
    frame_size: int | None = None
    frames: bool = False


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
            value). A string reads that state name, and a callable takes
            the state router and returns a ``(num_envs, ...)`` value.
        pinned: Whether every reset that neither draws nor sets the leaf
            passes its default to stable-envs, as SWM envs that read the
            leaf at every reset did.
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


def _swm_space(node, init=None):
    """SWM space of a stable-envs or Gymnasium leaf space."""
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
    dtype = np.dtype(node.dtype)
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


def seeded_bits(seeds, tag: int, count: int) -> np.ndarray:
    """``(n, count)`` uint64 hash values of ``(seed, tag, k)``.

    The value of a row depends only on its seed, ``tag`` and ``k``, so
    the same seed gives the same values in any batch.
    """
    seeds = np.asarray(seeds, np.int64).astype(np.uint64)
    key = _mix(_mix(seeds + _GOLDEN) ^ np.uint64(tag & (2**64 - 1)))
    k = np.arange(1, count + 1, dtype=np.uint64)
    return _mix(key[:, None] + k[None] * _GOLDEN)


def seeded_uniforms(seeds, tag: int, count: int) -> np.ndarray:
    """``(n, count)`` uniforms in [0, 1) of ``(seed, tag, k)``."""
    bits = seeded_bits(seeds, tag, count) >> np.uint64(11)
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


class VariationMap:
    """The SWM variation leaves of an id and how they reach stable-envs.

    ``variation_space`` is the SWM ``spaces.Dict`` of the leaves. A reset
    maps the SWM ``variation`` and ``variation_values`` options: the names
    of the leaves that stable-envs has go to stable-envs, which draws them;
    SWM draws its held leaves with one seeded generator per row seed and
    leaf, and passes the values of held leaves that have a ``path``.

    Args:
        leaves: ``{SWM leaf: Leaf}``.
        default: SWM leaves that a reset without the ``variation`` option
            draws, or None: stable-envs then draws its own default leaves,
            and the held leaves take their defaults.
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
        self._reset_paths: frozenset[str] = frozenset()
        self._rng = np.random.default_rng()

    def __or__(self, other: VariationMap) -> VariationMap:
        return _Union(self, other)

    def expand_spec(self, env) -> dict[str, Leaf]:
        """``{SWM leaf: Leaf}`` of this map for the stable-envs ``env``."""
        return dict(self._spec)

    def bind(self, env, rng: np.random.Generator | None = None) -> None:
        """Resolve the leaves against the stable-envs ``env``."""
        self._rng = rng if rng is not None else self._rng
        b = env.num_envs
        self._reset_paths = frozenset(leaf.path for leaf in env.reset_leaves)
        offsets = {p: (o, w) for p, o, w in env.variation_space.flat_layout()}
        tree = env.reset_tree_factory() if env.reset_tree_factory else None
        defaults = {leaf.path: leaf for leaf in env.reset_leaves}
        self.leaves = {}
        spaces = {}
        for name, leaf in self.expand_spec(env).items():
            space = leaf.space
            if space is None:
                (path,) = leaf.paths
                if path in offsets:
                    space = _swm_space(_walk(env.variation_space, path))
                elif path in defaults:
                    space = _reset_space(defaults[path], tree)
                else:
                    raise ValueError(
                        f'{type(env).__name__} has no variation leaf {path!r}'
                    )
            if leaf.read is None and not leaf.held and leaf.paths:
                path = leaf.paths[0]
                if path in defaults:
                    leaf = replace(leaf, read=path)
                elif path in offsets:
                    node = _walk(env.variation_space, path)
                    self._layout[name] = (
                        *offsets[path],
                        tuple(node.shape),
                    )
            if (
                leaf.read is None
                and not leaf.held
                and name not in self._layout
            ):
                raise ValueError(
                    f'variation leaf {name!r} needs a read: it is not one '
                    'stable-envs leaf'
                )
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

    def set_init_value(self, values: Mapping[str, Any]) -> dict:
        """Set the defaults of SWM leaves (the ``init_value`` argument).

        Returns:
            ``{stable-envs leaf: value}`` for ``env.set_variation``: the
            stable-envs leaves that keep a default themselves.

        Raises:
            ValueError: If a name is not a leaf, or a value is out of its
                leaf's space.
        """
        install = {}
        for name, value in values.items():
            if name not in self.leaves:
                raise ValueError(f'init_value: no variation leaf {name!r}')
            leaf, space = self.leaves[name], self.leaf_space(name)
            value = np.asarray(value, _value_dtype(space))
            value = value.reshape(_value_shape(space))
            if not _contains(space, value[None]):
                raise ValueError(
                    f'init_value: {name}={value.tolist()} is out of its space'
                )
            space.set_init_value(value.item() if value.ndim == 0 else value)
            if leaf.held:
                self._held[name][:] = value
            elif leaf.pinned or set(leaf.paths) & self._reset_paths:
                self._pins[name] = value
            else:
                for path in leaf.paths:
                    install[path] = self._snv(leaf, value)
        return install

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
        listed = names is not None or self.default is not None
        sampled = (
            self.expand(names if names is not None else self.default)
            if listed
            else []
        )
        unknown = sorted(set(values) - set(self.leaves))
        if unknown:
            raise ValueError(f'no variation leaves {unknown}')
        idx = np.flatnonzero(rows)
        snv_names, snv_values, pending = [], {}, {}
        for name in sampled:
            leaf = self.leaves[name]
            if not leaf.held:
                snv_names += leaf.paths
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
                value = new
                pending[name] = new
            elif name in values:
                value = np.asarray(values[name], dtype)
            elif name in self._pins and name not in sampled:
                value = np.asarray(self._pins[name], dtype)
            else:
                continue
            check = value[idx] if value.ndim > len(shape) else value[None]
            if not _contains(space, check):
                raise ValueError(
                    f'{name} values {check.tolist()} are out of the '
                    'variation space'
                )
            for path in leaf.paths:
                snv_values[path] = self._snv(leaf, value)
        if listed:
            out['variation'] = list(dict.fromkeys(snv_names))
        if snv_values:
            out['variation_values'] = snv_values
        return out, pending

    def _sample(self, name, space, idx, seeds, given) -> np.ndarray:
        """Draws of one held leaf for the rows ``idx``.

        A row with a seed draws from a hash of its seed and the leaf name,
        so the same seed gives the same value; the other rows draw from
        the pool's generator.
        """
        size = _size(space)
        u = np.empty((len(idx), size))
        seeded = given[idx]
        u[~seeded] = self._rng.random((int((~seeded).sum()), size))
        tag = zlib.crc32(name.encode())
        u[seeded] = seeded_uniforms(seeds[idx[seeded]], tag, size)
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


def _reset_space(leaf, tree):
    """SWM space of a stable-envs reset leaf."""
    from stable_worldmodel import spaces as swm_spaces

    default = np.asarray(leaf.default, leaf.dtype)
    if tree is not None:
        try:
            node = _walk(tree, leaf.path)
        except (KeyError, TypeError):
            node = None
        if node is not None and hasattr(node, 'low'):
            return swm_spaces.Box(
                low=np.asarray(node.low, leaf.dtype),
                high=np.asarray(node.high, leaf.dtype),
                shape=default.shape,
                dtype=np.dtype(leaf.dtype),
                init_value=default,
            )
    return swm_spaces.Box(
        low=-np.inf,
        high=np.inf,
        shape=default.shape,
        dtype=np.dtype(leaf.dtype),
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
    """

    def __init__(
        self,
        exclude: Sequence[str] = (),
        groups: Sequence[str] | None = None,
        default: Sequence[str] | None = None,
    ):
        super().__init__(default=default)
        self.exclude = frozenset(exclude)
        self.groups = None if groups is None else tuple(groups)

    def expand_spec(self, env) -> dict[str, Leaf]:
        paths = [
            *env.variation_names,
            *(leaf.path for leaf in env.reset_leaves),
        ]
        if self.groups is not None:
            paths = [p for p in paths if p.split('.')[0] in self.groups]
        return {p: Leaf(path=p) for p in paths if p not in self.exclude}


class Renamed(VariationMap):
    """stable-envs leaves under SWM names.

    Args:
        names: ``{SWM leaf: stable-envs leaf}``.
        pinned: SWM leaves that every reset that neither draws nor sets
            them passes at their default.
        default: As :class:`VariationMap`.
    """

    def __init__(
        self,
        names: Mapping[str, str],
        pinned: Sequence[str] = (),
        default: Sequence[str] | None = None,
    ):
        super().__init__(
            {
                k: Leaf(path=v, pinned=k in set(pinned))
                for k, v in names.items()
            },
            default=default,
        )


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
        default = first.default if first.default is not None else None
        if default is None and second.default is not None:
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
        source_columns: Whether each key of ``env.source_info`` is an info
            column.
        full_state_render: Whether the class draws only a State of every
            env. The pool then draws the rows of a partial reset from the
            RenderState of ``env.to_render_state``.
    """

    legacy: Mapping[str, Callable[[SnvPool, int], Any]] = {}
    source_columns = False
    full_state_render = False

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

    def reset_options(self, options: dict, rows: np.ndarray) -> dict:
        """stable-envs reset options of the SWM ``options``.

        ``variation`` and ``variation_values`` go through the variation map
        after this call. A value given for each env is a ``(num_envs,
        ...)`` array (see :meth:`SnvPool.reset`).

        Args:
            options: The SWM reset options.
            rows: ``(num_envs,)`` bool mask of the envs that reset.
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
        """The info columns that come from the env, ``(num_envs, ...)``.

        Values can be tensors on the env device; the pool moves them to the
        host in one transfer.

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
            cols = {k: info[k] for k in info.keys()}
        for k in names:
            if k not in cols:
                cols[k] = state[k]
        return cols

    def gym_info(self, info: dict, phase: str) -> dict:
        """The info of a ``gym.make`` env.

        Args:
            info: Info of env 0 from the info columns: Python scalars for
                0-d values, NumPy arrays, and strings.
            phase: ``'reset'`` or ``'step'``.
        """
        return info

    def dataset_options(self, init_row: dict, goal_row: dict) -> dict:
        """Reset options that start an env at a dataset row.

        Args:
            init_row: ``{column: value}`` at the start step of the episode.
            goal_row: ``{'goal_<column>': value}`` at the goal step, and
                ``'goal'`` for the frame.

        Raises:
            NotImplementedError: If the id has no dataset mapping.
        """
        raise NotImplementedError(f'{self.record_id()}: {W8}')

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
        render_size: Size of the frames that the SWM env drew.
        action_dtype: dtype of a continuous action space, or None for the
            dtype of the stable-envs action. The action space is discrete
            when the stable-envs action dtype is not floating.
        adapter: The :class:`Adapter` class of the id.
    """

    cls: str
    env_name: str | None
    observation_space: gym.Space
    observation: tuple[str, ...]
    info: tuple[str, ...] = ()
    names: Mapping[str, Any] = field(default_factory=dict)
    goal: bool = False
    render_size: int = 224
    action_dtype: Any = None
    adapter: type[Adapter] = Adapter


__all__ = [
    'W8',
    'Adapter',
    'Config',
    'Leaf',
    'Native',
    'Record',
    'Renamed',
    'SwmHeld',
    'VariationMap',
    'per_row',
]
