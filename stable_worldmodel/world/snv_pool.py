"""SnvPool: the ``EnvPool`` interface over one batched stable-envs env.

``World`` uses it for the ``swm/*`` ids in
:data:`stable_worldmodel.envs.snv.RECORDS`. One ``stable_envs`` environment
steps every env, so there is no Gymnasium env per row. The pool records the
info columns that ``MegaWrapper`` records for the Gymnasium ids. Policies
read the state through :attr:`SnvPool.state`; ``pool.envs[i].unwrapped``
still works for one release and reads ``pool.state[i]``.

The pool holds the parts that every id shares: the device, seeds and rows,
one ``source_info`` per State, one host transfer per reset or step, frames
and ``render_time``, and the info buffers. It also writes into the env the
State that an adapter returns from ``after_reset``, and the State that
:meth:`SnvPool.update_state` takes. The :class:`Adapter` of the id
holds the rest (see :mod:`stable_worldmodel.envs.snv.core`).
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from typing_extensions import deprecated

from stable_worldmodel.envs.snv import RECORDS
from stable_worldmodel.envs.snv.core import (
    Adapter,
    Record,
    _seeded_bits,
    frame_shape,
)
from stable_worldmodel.wrapper.default import _resolve_resample

# PIL resample constant -> torchvision mode. PIL's NEAREST picks the pixel
# that torchvision's 'nearest-exact' picks.
_INTERPOLATION = {0: 'nearest-exact', 2: 'bilinear', 3: 'bicubic'}
_BILINEAR = 2
_ID_TAG = 0x1D
_RNG_TAG = 0x5EED


def resize_frames(
    frames: torch.Tensor, shape: tuple[int, int], resample: int = _BILINEAR
) -> torch.Tensor:
    """``(n, H, W, 3)`` frames resized to ``shape`` with antialiasing.

    Nearest, bilinear and bicubic resize the batch in one call on the device
    of ``frames``. The other PIL filters resize each frame with PIL on the
    CPU.

    Args:
        frames: ``(n, h, w, 3)`` uint8 frames.
        shape: ``(H, W)`` of the result.
        resample: PIL resample constant.
    """
    if resample not in _INTERPOLATION:
        from PIL import Image

        height, width = shape
        out = np.stack(
            [
                np.asarray(
                    Image.fromarray(f).resize((width, height), resample)
                )
                for f in frames.cpu().numpy()
            ]
        )
        return torch.from_numpy(out).to(frames.device)
    from torchvision.transforms.v2 import InterpolationMode
    from torchvision.transforms.v2.functional import resize

    mode = InterpolationMode(_INTERPOLATION[resample])
    chw = frames.permute(0, 3, 1, 2)
    chw = resize(chw, list(shape), mode, antialias=True)
    return chw.permute(0, 2, 3, 1)


def _np_dtype(dtype: torch.dtype) -> np.dtype:
    return torch.empty(0, dtype=dtype).numpy().dtype


def _zeros(value, batch: int):
    if torch.is_tensor(value):
        return value.new_zeros((batch, *value.shape[1:]))
    return np.zeros((batch, *value.shape[1:]), value.dtype)


def _copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy().copy()
    if isinstance(value, np.ndarray):
        return value.copy()
    return [list(v) if isinstance(v, list) else v for v in value]


def _numpy(value, batch: int) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.ndim and value.shape[0] == batch:
        return value
    return np.broadcast_to(value, (batch, *value.shape)).copy()


def _to_host(values: Mapping[str, Any], batch: int) -> dict[str, Any]:
    """NumPy copies of ``values``, with one transfer for all device tensors."""
    device = {
        k: v.detach()
        for k, v in values.items()
        if torch.is_tensor(v) and v.device.type != 'cpu'
    }
    out = {}
    if device:
        parts = [
            v.contiguous().reshape(-1).view(torch.uint8)
            for v in device.values()
        ]
        flat = torch.cat(parts).cpu().numpy()
        start = 0
        for (k, v), part in zip(device.items(), parts, strict=True):
            n = part.numel()
            dtype = _np_dtype(v.dtype)
            out[k] = flat[start : start + n].view(dtype).reshape(v.shape)
            start += n
    for k, v in values.items():
        if k not in out:
            out[k] = _numpy(v, batch)
    return out


class StateRouter:
    """Read-only view of the state of every env at this step.

    A name is read, in this order, from the record names of the id, from
    the State fields (a chain of names reads the one field whose name ends
    with it, as ``stable_envs.Fields`` does), from the variation leaves of
    the episode, from the last value of the info columns, and as
    ``source_info.<key>`` from ``env.source_info``. ``'variation:<path>'``
    reads the installed stable-envs variation leaf ``<path>``. Every value
    is on the env device.
    ``state.agent.position`` is a ``(num_envs, ...)`` tensor and
    ``state[i]`` is env ``i``, with NumPy values. ``state['a.b']`` reads
    the chain ``a.b``.

    Raises:
        AttributeError: If a name is not a field, an adapter name, a
            variation leaf, or a part of one of them.
        ValueError: If a chain ends more than one State field and the
            adapter does not name it.
    """

    __slots__ = (
        '_fields',
        '_names',
        '_variation',
        '_source',
        '_chain',
        '_columns',
        '_leaf',
    )

    def __init__(
        self,
        fields,
        names: Mapping,
        variation: Mapping[str, Any],
        source: Callable[[], Any] | None = None,
        chain: tuple[str, ...] = (),
        columns: Mapping[str, Any] | None = None,
        leaf: Callable[[str], Any] | None = None,
    ):
        object.__setattr__(self, '_fields', fields)
        object.__setattr__(self, '_names', names)
        object.__setattr__(self, '_variation', variation)
        object.__setattr__(self, '_source', source)
        object.__setattr__(self, '_chain', chain)
        object.__setattr__(
            self, '_columns', {} if columns is None else columns
        )
        object.__setattr__(self, '_leaf', leaf)

    def __getattr__(self, name: str):
        if name.startswith('_'):
            raise AttributeError(name)
        try:
            return self._resolve((*self._chain, name))
        except KeyError as error:
            raise AttributeError(error.args[0]) from None

    def __getitem__(self, key):
        if isinstance(key, str):
            if key.startswith('variation:') and self._leaf is not None:
                return self._leaf(key[len('variation:') :])
            return self._resolve((*self._chain, *key.split('.')))
        return _Row(self, key)

    def __setattr__(self, name, value):
        raise AttributeError('the state is read-only')

    def __dir__(self):
        names = {*self._names, *self._variation, *self._columns}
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

    def _at(self, chain: tuple[str, ...]) -> StateRouter:
        return StateRouter(
            self._fields,
            self._names,
            self._variation,
            self._source,
            chain,
            self._columns,
            self._leaf,
        )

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
        if dotted in self._columns:
            return self._columns[dotted]
        if chain[0] == 'source_info' and self._source is not None:
            if len(chain) == 1:
                return self._at(chain)
            return self._source()['/'.join(chain[1:])]
        if ambiguous is not None:
            raise ambiguous
        prefix = dotted + '.'
        if node is not None or any(
            k.startswith(prefix) for k in (*self._names, *self._variation)
        ):
            return self._at(chain)
        raise KeyError(f'the state has no name {dotted!r}')

    def _root(self) -> StateRouter:
        if not self._chain:
            return self
        return self._at(())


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
        adapter = self._pool.adapter
        if name in adapter.legacy:
            return adapter.legacy[name](self._pool, self._index)
        if name in adapter.exposed:
            return getattr(adapter, name)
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


def _same(a, b) -> bool:
    if isinstance(a, Mapping) or isinstance(b, Mapping):
        return (
            isinstance(a, Mapping)
            and isinstance(b, Mapping)
            and (a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a))
        )
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(
            _same(x, y) for x, y in zip(a, b, strict=True)
        )
    try:
        x, y = np.asarray(a), np.asarray(b)
        return x.shape == y.shape and bool(np.array_equal(x, y))
    except (TypeError, ValueError):
        return a is b


def _stack(values: list, rows: np.ndarray):
    """One value if every reset env has the same, else one value per env."""
    picked = [values[i] for i in np.flatnonzero(rows)]
    first = picked[0]
    if all(_same(first, v) for v in picked[1:]):
        return first
    filled = [v if rows[i] else first for i, v in enumerate(values)]
    if any(isinstance(v, Mapping) for v in picked):
        return filled
    try:
        return np.stack([np.asarray(v) for v in filled])
    except ValueError:
        raise ValueError(
            'per-env reset option values must have the same shape'
        ) from None


def stack_options(options, rows: np.ndarray) -> dict:
    """One options dict from one dict, or a list of one dict per env.

    A value that every reset env has the same stays one value; other values
    become ``(num_envs, ...)`` arrays, also inside ``variation_values``, and
    dicts become a list of one dict per env.

    Raises:
        ValueError: If the list does not have one entry per env, or the
            reset envs do not all give the same keys.
        NotImplementedError: If the reset envs give different
            ``variation`` lists.
    """
    if options is None:
        return {}
    if isinstance(options, Mapping):
        return dict(options)
    options = [dict(o or {}) for o in options]
    if len(options) != len(rows):
        raise ValueError(
            f'expected {len(rows)} option dicts, got {len(options)}'
        )
    picked = [options[i] for i in np.flatnonzero(rows)]
    if not picked:
        return {}
    keys = set().union(*picked)
    if any(set(o) != keys for o in picked):
        raise ValueError(
            'every env that resets must give the same reset option keys'
        )
    out = {}
    for key in keys:
        values = [o.get(key, picked[0][key]) for o in options]
        if key == 'variation':
            if not all(_same(picked[0][key], o[key]) for o in picked):
                raise NotImplementedError(
                    'envs that run on stable-envs take one variation list '
                    'for every env'
                )
            out[key] = picked[0][key]
        elif key == 'variation_values':
            leaves = set(picked[0][key])
            if any(set(o[key]) != leaves for o in picked):
                raise ValueError(
                    'every env that resets must give the same '
                    'variation_values leaves'
                )
            out[key] = {
                leaf: _stack([v[leaf] for v in values], rows)
                for leaf in leaves
            }
        else:
            out[key] = _stack(values, rows)
    return out


def _group_values(group: str, leaves, values, batch: int) -> np.ndarray:
    """``variation.<group>`` as ``MegaWrapper`` gives it: one nested dict of
    the leaf values for each env."""
    out = np.empty(batch, dtype=object)
    for i in range(batch):
        tree: dict = {}
        for leaf in leaves:
            *parents, name = leaf[len(group) + 1 :].split('.')
            node = tree
            for part in parents:
                node = node.setdefault(part, {})
            node[name] = values[leaf][i].copy()
        out[i] = tree
    return out


def _row(buf, i: int):
    if isinstance(buf, list):
        return buf[i][0]
    value = buf[i, 0]
    return value.numpy() if torch.is_tensor(value) else value


def _put(infos: dict, key: str, i: int, value) -> None:
    buf = infos.get(key)
    if buf is None:
        sample = np.asarray(value)
        b = len(next(iter(infos.values())))
        if sample.dtype == object or sample.dtype.kind in 'US':
            buf = [[None] for _ in range(b)]
        else:
            buf = np.zeros((b, 1, *sample.shape), sample.dtype)
        infos[key] = buf
    if isinstance(buf, list):
        buf[i][0] = value
    elif torch.is_tensor(buf):
        buf[i, 0] = torch.as_tensor(np.asarray(value))
    else:
        buf[i, 0] = value


class _RowEnv(gym.Env):
    """One env of a :class:`SnvPool` as a Gymnasium env, under the
    ``extra_wrappers``. The pool resets and steps the env first; ``reset``
    and ``step`` return its outputs. As in ``EnvPool``, the pool keeps the
    info that the wrappers return and drops the observation."""

    metadata = {'render_modes': ['rgb_array']}
    render_mode = 'rgb_array'

    def __init__(self, pool: SnvPool):
        self.observation_space = pool.single_observation_space
        self.action_space = pool.single_action_space
        self.out: tuple = ()

    def reset(self, *, seed=None, options=None):
        return self.out

    def step(self, action):
        return self.out

    def render(self):
        return self.out[-1].get('pixels')


class SnvPool:
    """``EnvPool`` interface over one ``stable_envs`` environment.

    ``reset`` and ``step`` return the info columns that ``MegaWrapper``
    gives for the Gymnasium ids, stacked as ``(num_envs, 1, ...)``.

    ``reset`` and ``step`` return a new dict over the pool's buffers, so a
    caller can replace an entry, as ``World.evaluate`` does with the
    dataset goal columns.

    stable-envs draws ``pixels`` and ``goal`` at the size that the SWM env
    drew (``Record.render_size``, square or ``(H, W)``), and the pool
    resizes the whole batch in one call on the device of the frames, as
    ``MegaWrapper`` resized each frame with PIL. A reset draws frames only for the envs
    that reset.

    ``extra_wrappers`` wrap one Gymnasium view of each env. After each reset
    or step, the pool gives the info of each env to its wrappers and keeps
    what they return: the info, the frames, the reward and the flags, as
    ``EnvPool`` keeps them. The wrappers of
    :mod:`stable_worldmodel.wrapper.visual` work this way. A wrapper cannot
    change the action, because the batch steps before the wrappers run.

    Args:
        env_name: ``swm/*`` id with a record in
            :data:`stable_worldmodel.envs.snv.RECORDS`.
        image_shape: ``(H, W)`` of ``pixels`` and ``goal``. None records no
            ``pixels`` and keeps ``goal`` at the size it is drawn.
        max_episode_steps: Steps after which an env is truncated, or None.
        image_resample: PIL resample filter, by name or constant;
            ``'bilinear'`` by default. It applies only when the frames are
            resized. Filters other than nearest, bilinear and bicubic
            resize each frame with PIL on the CPU, with a warning.
        image_transform: Callable applied to ``pixels``. It gets the
            ``(n, 3, H, W)`` uint8 batch; if it fails on a batch, it gets
            each frame as a PIL image, as in ``MegaWrapper``, with a
            warning.
        goal_transform: Callable applied to ``goal``, as ``image_transform``.
        extra_wrappers: ``gym.Wrapper`` factories, applied to each env as
            ``World`` applies them after ``MegaWrapper``.
        device: Device of the stable-envs environment, ``'cpu'`` by
            default; ``'cuda'`` is an opt-in.
        **kwargs: SWM constructor arguments of the id.

    Raises:
        NotImplementedError: If an extra wrapper is a ``gym.ActionWrapper``.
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
        extra_wrappers: list | None = None,
        device: str = 'cpu',
        **kwargs: Any,
    ):
        import stable_envs as snv

        self.spec = gym.spec(env_name)
        self._rng = np.random.default_rng()
        self.adapter: Adapter = RECORDS[env_name].adapter(RECORDS[env_name])
        config = self.adapter.configure(kwargs)
        self.record: Record = config.record
        self.adapter.record = config.record
        self.cls = config.cls
        self.env_name = self.record.env_name
        self.frame_size = config.frame_size or self.record.render_size
        self.frame_shape = frame_shape(self.frame_size)
        self._wants_frames = config.frames
        if image_shape is not None:
            image_shape = tuple(int(n) for n in image_shape)
        native = getattr(snv, self.cls).native_size
        height, width = frame_shape(self.record.render_size)
        make = dict(config.kwargs)
        make.setdefault('device', device)
        if height == width and native in (None, height):
            make.setdefault('size', height)
        self.env = snv.make(self.cls, num_envs=num_envs, **make)
        self.device = self.env.device
        self.image_shape = image_shape
        self.max_episode_steps = max_episode_steps
        resample = _resolve_resample(image_resample)
        self._resample = _BILINEAR if resample is None else resample
        drawn = tuple(self.env.frame_spec.shape[:2])
        if image_shape is not None and image_shape != drawn:
            if self._resample not in _INTERPOLATION:
                warnings.warn(
                    f'{env_name}: image_resample {image_resample!r} has no '
                    'batched resize, so each frame is resized with PIL on '
                    'the CPU. This is much slower than nearest, bilinear or '
                    'bicubic, which resize the whole batch in one call.',
                    UserWarning,
                    stacklevel=3,
                )
        self._transforms = {'pixels': image_transform, 'goal': goal_transform}
        self._batched = {'pixels': True, 'goal': True}
        self.seeds = np.zeros(num_envs, dtype=np.int64)
        self._steps = np.zeros(num_envs, dtype=np.int64)
        self._ids = np.zeros(num_envs, dtype=np.int64)
        self._watch: list[str] = []
        self._groups: dict[str, list[str]] = {}
        self._render_states = callable(
            getattr(self.env, 'to_render_state', None)
        )
        self._last_columns: dict[str, Any] = {}
        self._frame_cache: dict[tuple, tuple[torch.Tensor, float]] = {}
        self._state = None
        self._source = None
        self._snapshot: dict[str, np.ndarray] = {}
        self._device_snapshot: dict[str, torch.Tensor] = {}
        self._columns: tuple[str, ...] = ()
        self._router: StateRouter | None = None
        self._infos: dict[str, Any] | None = None
        self.adapter.bind(self)
        self.adapter.variation.set_init_value(config.init_value)
        self._names = dict(self.record.names)
        self.single_action_space = self._action_space()
        self.action_space = gym.vector.utils.batch_space(
            self.single_action_space, num_envs
        )
        self.single_observation_space = self.record.observation_space
        self.observation_space = gym.vector.utils.batch_space(
            self.single_observation_space, num_envs
        )
        self._wrapped = [
            self._wrap(_RowEnv(self), extra_wrappers or ())
            for _ in range(num_envs if extra_wrappers else 0)
        ]

    def _wrap(self, env: gym.Env, factories) -> gym.Env:
        for make in factories:
            env = make(env)
        node = env
        while isinstance(node, gym.Wrapper):
            if isinstance(node, gym.ActionWrapper):
                raise NotImplementedError(
                    f'{self.spec.id}: {type(node).__name__} is a '
                    'gym.ActionWrapper; the batch steps before the extra '
                    'wrappers run, so they cannot change the action'
                )
            node = node.env
        return env

    def _action_space(self) -> gym.Space:
        if self.record.action_space is not None:
            return self.record.action_space
        spec = self.env.action_spec
        if not spec.dtype.is_floating_point:
            low = int(np.asarray(spec.low).reshape(-1)[0])
            n = spec.discrete_n
            if n is None:
                n = int(np.asarray(spec.high).reshape(-1)[0]) - low + 1
            if tuple(spec.shape) == (1,):
                return gym.spaces.Discrete(int(n), start=low)
            return gym.spaces.MultiDiscrete(
                np.full(spec.shape, int(n)), start=np.full(spec.shape, low)
            )
        dtype = self.record.action_dtype
        if dtype is None:
            dtype = _np_dtype(spec.dtype)
        low, high = (
            np.broadcast_to(np.asarray(v, dtype), spec.shape)
            for v in (spec.low, spec.high)
        )
        return gym.spaces.Box(low, high, dtype=dtype)

    @property
    def num_envs(self) -> int:
        """Number of envs in the pool."""
        return self.env.num_envs

    @property
    def variation_space(self):
        """SWM variation space of the id (an SWM ``spaces.Dict``)."""
        return self.adapter.variation.space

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
                snv.Fields(self._state),
                self._names,
                self._device_snapshot,
                self.source_info,
                columns=self._last_columns,
                leaf=self.installed_leaf,
            )
        return self._router

    def installed_leaf(self, path: str) -> torch.Tensor:
        """``(num_envs, ...)`` values of the installed stable-envs variation
        leaf ``path``, on the env device.

        Raises:
            KeyError: If the class has no such variation leaf.
        """
        return self.adapter.variation.installed_leaf(path)

    def source_info(self):
        """``env.source_info`` of the current State, computed once."""
        if self._source is None:
            self._source = self.env.source_info(self._state)
        return self._source

    @property
    @deprecated('env.envs is deprecated; read policy.state')
    def envs(self) -> list[_LegacyEnv]:
        return [_LegacyEnv(self, i) for i in range(self.num_envs)]

    @property
    def columns(self) -> tuple[str, ...]:
        """Info columns from the env at the last reset or step."""
        return self._columns

    def variation_values(self) -> dict[str, np.ndarray]:
        """``{leaf: (num_envs, ...) array}``: the variation of each env at
        its last reset."""
        return self._snapshot

    def reset(
        self,
        seed: int | list[int | None] | None = None,
        options: dict | list[dict | None] | None = None,
        mask: np.ndarray | None = None,
    ) -> tuple[None, dict]:
        """Reset envs and return the stacked info dict.

        A reset env with a seed starts the episode that this seed starts in
        a full reset. A seeded reset also reseeds the pool's generator, so
        the SWM-drawn values and ids of later unseeded resets follow from
        the seed, as the stable-envs leaves do.

        Args:
            seed: Base int (env ``i`` gets ``seed + i``), one seed or None
                per env, or None.
            options: Reset options, one dict for every env or one dict per
                env. Per-env values are stacked into ``(num_envs, ...)``
                arrays (see :func:`stack_options`).
            mask: If given, only the envs where ``mask[i]`` is true reset.
                The others keep their state and info.
        """
        rows = self._rows(mask)
        values, given = self._seeds(seed)
        if (rows & given).any():
            self._reseed(values[rows & given])
        given_options = options
        options = stack_options(options, rows)
        watch = options.get('variation')
        previous = None if self._state is None else self.state
        snv_options = self.adapter.reset_options(dict(options), rows, previous)
        snv_options, pending = self.adapter.variation.options(
            snv_options, rows, values, given
        )
        if mask is None and not isinstance(seed, list | tuple | np.ndarray):
            state = self.env.reset(
                seed=None if seed is None else int(seed),
                options=snv_options or None,
            )
        else:
            picked = np.where(rows & given, values, None)
            state = self.env.reset(
                seed=list(picked), options=snv_options or None, rows=rows
            )
        self._set_state(state)
        changed = self.adapter.after_reset(state, options, rows)
        if changed is not state:
            self.env.set_state(changed, rows=rows)
            self._set_state(self.env.get_state())
        self.adapter.variation.commit(pending)
        self.seeds[rows & given] = values[rows & given]
        if watch is not None:
            variation = self.adapter.variation
            self._watch = variation.expand(watch)
            self._groups = {}
            for name in watch:
                leaves = variation.expand([name])
                if name != 'all' and leaves != [name]:
                    self._groups[name] = leaves
        idx = np.flatnonzero(rows)
        snap = self._read_variation(rows)
        self._steps[idx] = 0
        self._ids[idx] = self._new_ids(idx, values, given)
        b = self.num_envs
        cols, images = self._gather(rows, None, snap=snap)
        self._store(
            idx,
            cols,
            images,
            full=mask is None,
            action=self._no_action(),
            reward=np.full(b, np.nan),
            terminated=np.zeros(b, bool),
            truncated=np.zeros(b, bool),
        )
        if self._wrapped:
            per_env = (
                given_options if isinstance(given_options, list) else None
            )
            for i in idx:
                env = self._wrapped[i]
                env.unwrapped.out = (self._observation_of(i), self._info_of(i))
                _, info = env.reset(
                    seed=int(values[i]) if given[i] else None,
                    options=per_env[i] if per_env else given_options,
                )
                for k, v in info.items():
                    _put(self._infos, k, i, v)
        return None, dict(self._infos)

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
        space = self.single_action_space
        shape = space.shape
        actions = np.asarray(actions, dtype=space.dtype).reshape(b, *shape)
        held = np.where(rows.reshape(-1, *([1] * len(shape))), actions, 0)
        held = held.astype(space.dtype)
        env_actions = held.reshape(b, -1) if shape == () else held
        out = self.env.step(
            torch.as_tensor(
                env_actions,
                dtype=self.env.action_spec.dtype,
                device=self.env.device,
            ),
            rows=None if mask is None else rows,
            states=None,
            frames=None,
        )
        self._set_state(out['state'])
        keys = out.keys()
        idx = np.flatnonzero(rows)
        flags = ('reward', 'terminated', 'truncated')
        cols, images = self._gather(
            rows, out, {k: out[k] for k in flags if k in keys}
        )
        reward = cols.pop('reward', np.zeros(b)).astype(np.float64)
        terminated = cols.pop('terminated', np.zeros(b, bool)).astype(bool)
        truncated = cols.pop('truncated', np.zeros(b, bool)).astype(bool)
        self._steps[rows] += 1
        if self.max_episode_steps is not None:
            truncated |= self._steps >= self.max_episode_steps
        reward[~rows] = 0
        terminated[~rows] = False
        truncated[~rows] = False
        self._store(
            idx,
            cols,
            images,
            action=held,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
        )
        if self._wrapped:
            self._step_wrapped(idx, held, reward, terminated, truncated)
        return (
            None,
            reward.astype(np.float32),
            terminated,
            truncated,
            dict(self._infos),
        )

    def _observation_of(self, i: int):
        """The observation of env ``i``, as ``gym.make`` gives it."""
        names = self.record.observation
        if names == ('observation',):
            return _row(self._infos['observation'], i).copy()
        return {k: _row(self._infos[k], i).copy() for k in names}

    def _info_of(self, i: int) -> dict:
        """The info of env ``i``, as one Gymnasium env gives it."""
        return {k: _row(buf, i) for k, buf in self._infos.items()}

    def _step_wrapped(self, idx, actions, reward, terminated, truncated):
        """Give the step of each env in ``idx`` to its extra wrappers and
        keep what they return."""
        for i in idx:
            env = self._wrapped[i]
            env.unwrapped.out = (
                self._observation_of(i),
                float(reward[i]),
                bool(terminated[i]),
                bool(truncated[i]),
                self._info_of(i),
            )
            _, reward[i], terminated[i], truncated[i], info = env.step(
                actions[i]
            )
            info.update(
                reward=reward[i],
                terminated=terminated[i],
                truncated=truncated[i],
            )
            for k, v in info.items():
                _put(self._infos, k, i, v)

    def update_state(
        self, state, rows=None, snap: bool = False, write: bool = True
    ) -> dict[str, np.ndarray]:
        """Write a State that changed between steps and update the info.

        For a change that an adapter makes outside reset and step, such as
        a new target mid-episode. The pool writes ``rows`` of ``state`` into
        the env with ``env.set_state``. The env columns, frames and ``goal``
        of ``rows`` are drawn again; the other columns keep their values.

        Args:
            state: The new State of every env.
            rows: ``(num_envs,)`` bool mask of the changed envs, or None
                for every env.
            snap: Whether the variation columns of ``rows`` take the
                variation of the new State, such as a new target position.
                If False, they keep the values of the episode start.
            write: Whether to write ``state`` into the env. False when the
                env already holds it, such as the State that a stable-envs
                call returns after it changed the env.

        Returns:
            ``{column: (num_envs, ...) array}`` copies of the env columns.
        """
        mask = self._rows(rows)
        if write:
            self.env.set_state(state, rows=mask)
            state = self.env.get_state()
        self._set_state(state)
        values = self._read_variation(mask) if snap else None
        cols, images = self._gather(mask, None, snap=values)
        env_cols = {k: _copy(cols[k]) for k in self._columns}
        self._store(np.flatnonzero(mask), cols, images)
        return env_cols

    def dataset_options(
        self, init_rows: list, goal_rows: list, callables=None
    ) -> list[dict]:
        """Reset options of each env from its dataset rows, with
        :meth:`Adapter.dataset_options`.

        Raises:
            NotImplementedError: If ``callables`` has a method that the
                mapping does not do (``Adapter.dataset_callables``). These
                ids have no SWM env object to call it on.
        """
        methods = sorted(
            {spec['method'] for spec in callables or ()}
            - set(self.adapter.dataset_callables)
        )
        if methods:
            raise NotImplementedError(
                f'{self.spec.id}: evaluate(dataset=...) cannot call '
                f'{methods}. This id runs on one batched stable-envs env, '
                'which has no SWM env object to call them on. Its dataset '
                'mapping starts each env with reset options and does '
                f'{sorted(self.adapter.dataset_callables)}.'
            )
        return [
            self.adapter.dataset_options(init, goal, callables)
            for init, goal in zip(init_rows, goal_rows, strict=True)
        ]

    def get_episode_data(self, index: int) -> dict | None:
        """Episode data of env ``index``; these envs have none."""
        return None

    def close(self):
        """Release the stable-envs environment."""
        self.env.close()

    def _no_action(self) -> np.ndarray:
        """The ``action`` column after a reset, as ``MegaWrapper`` gives it:
        NaN cast to int64."""
        dtype = self.single_action_space.dtype
        if np.dtype(dtype).kind in 'iu':
            return np.full(self.action_space.shape, np.iinfo(np.int64).min)
        return np.full(self.action_space.shape, np.nan, dtype)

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

    def _new_ids(self, idx, seeds, given) -> np.ndarray:
        """Episode ids of the rows ``idx``; a seeded row's id follows from
        its seed."""
        out = np.empty(len(idx), np.int64)
        seeded = given[idx]
        free = int((~seeded).sum())
        out[~seeded] = self._rng.integers(0, np.iinfo(np.int64).max, free)
        bits = _seeded_bits(seeds[idx[seeded]], _ID_TAG, 1)[:, 0]
        out[seeded] = (bits >> np.uint64(1)).astype(np.int64)
        return out

    def _reseed(self, seeds: np.ndarray) -> None:
        """Restart the pool's generator, which the variation map shares,
        from the seeds of a reset."""
        entropy = [int(v) % 2**64 for v in seeds] + [_RNG_TAG]
        fresh = np.random.default_rng(np.random.SeedSequence(entropy))
        self._rng.bit_generator.state = fresh.bit_generator.state

    def _set_state(self, state):
        self._state = state
        self._router = None
        self._source = None
        self._frame_cache.clear()

    def _read_variation(self, rows) -> dict[str, Any]:
        """Read the variation of ``rows``, which holds for the episode."""
        import stable_envs as snv

        variation = self.adapter.variation
        router = StateRouter(
            snv.Fields(self._state),
            self._names,
            {},
            self.source_info,
            leaf=self.installed_leaf,
        )
        values = variation.read(router, self.env.get_variation())
        pick = torch.as_tensor(np.flatnonzero(rows), device=self.device)
        for name, value in values.items():
            space = variation.leaf_space(name)
            discrete = hasattr(space, 'n')
            dtype = np.dtype(np.int64 if discrete else space.dtype)
            shape = (self.num_envs, *(() if discrete else space.shape))
            if not torch.is_tensor(value):
                value = np.asarray(value).astype(dtype, copy=False)
            value = torch.as_tensor(value, device=self.device)
            value = value.to(torch.from_numpy(np.empty(0, dtype)).dtype)
            value = value.reshape(shape)
            values[name] = value
            if name not in self._device_snapshot:
                self._device_snapshot[name] = value.clone()
            else:
                self._device_snapshot[name][pick] = value[pick]
        self._router = None
        return values

    def _write_snapshot(self, rows, values: Mapping[str, np.ndarray]):
        """Keep the host values of ``rows`` from :meth:`_read_variation`."""
        for name, value in values.items():
            if name not in self._snapshot:
                self._snapshot[name] = value.copy()
            else:
                self._snapshot[name][rows] = value[rows]

    def _render(self, idx, goal=False) -> torch.Tensor:
        """``(n, H, W, 3)`` frames of the rows ``idx`` at the drawn size,
        from their RenderState if the class has ``to_render_state``, else
        with their compiled variation."""
        if len(idx) == self.num_envs and not goal:
            return self.env.render()
        pick = torch.as_tensor(idx, dtype=torch.long)
        if goal:
            state = self._state[pick.to(self._state.device)]
            state = self.env.goal_render_state(state)
        elif self._render_states:
            state = self.env.to_render_state(self._state)
            return self.env.render(state[pick.to(state.device)])
        else:
            state = self._state[pick.to(self._state.device)]
        if self._render_states:
            return self.env.render(state)
        variation = self.env.get_variation()
        return self.env.render(
            state, style=variation[pick.to(variation.device)]
        )

    def frames(self, idx, goal: bool = False) -> torch.Tensor:
        """``(n, H, W, 3)`` uint8 frames of the rows ``idx`` at the drawn
        size, on the env device, drawn once per State.

        Args:
            idx: Indices of the rows.
            goal: Whether to draw the goal frame of each row (the goal
                render state of the class) instead of the current frame.
        """
        return self._drawn(idx, goal)[0]

    def _drawn(self, idx, goal: bool = False) -> tuple[torch.Tensor, float]:
        """``(frames, seconds)`` of the rows ``idx`` at this State."""
        key = (goal, tuple(int(i) for i in idx))
        cache = self._frame_cache
        if key not in cache:
            start = time.perf_counter()
            frames = self._render(idx, goal=goal)
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            cache[key] = (frames, time.perf_counter() - start)
        return cache[key]

    def _images(self, idx, reset: bool) -> tuple[dict, float | None]:
        images, elapsed = {}, None
        if self.image_shape is not None:
            frames, elapsed = self._drawn(idx)
            images['pixels'] = self._frames('pixels', frames)
        if reset and self.record.goal:
            images['goal'] = self._frames('goal', self.frames(idx, goal=True))
        return images, elapsed

    def _frames(self, key: str, frames: torch.Tensor):
        """``pixels`` or ``goal`` values of ``(n, H, W, 3)`` uint8 frames."""
        shape = self.image_shape
        if shape is not None and tuple(frames.shape[1:3]) != shape:
            frames = resize_frames(frames, shape, self._resample)
        transform = self._transforms[key]
        if transform is None:
            return frames
        return self._transform(key, transform, frames)

    def _transform(self, key, transform, frames: torch.Tensor):
        if self._batched[key]:
            batch = frames.permute(0, 3, 1, 2).contiguous()
            try:
                out = transform(batch)
            except (TypeError, AttributeError):
                # A transform of PIL images fails on a tensor batch.
                out = None
            if torch.is_tensor(out) and out.shape[:1] == batch.shape[:1]:
                return out.cpu()
            self._batched[key] = False
            warnings.warn(
                f'{self.spec.id}: the {key} transform does not take a '
                'batch, so it runs on each frame as a PIL image',
                stacklevel=3,
            )
        from PIL import Image

        return torch.stack(
            [
                torch.as_tensor(np.array(transform(Image.fromarray(f))))
                for f in frames.cpu().numpy()
            ]
        )

    def _gather(self, rows, out, extra=None, snap=None) -> tuple[dict, dict]:
        """Info columns and frames of this reset or step, moved to the host
        in one transfer."""
        b = self.num_envs
        idx = np.flatnonzero(rows)
        cols = self.adapter.columns(self.state, out, self.source_info, rows)
        cols = self._merge_columns(cols, idx, out is None)
        self._columns = tuple(cols)
        if self._wants_frames and self.image_shape is None:
            self._drawn(idx)
        images, elapsed = self._images(idx, reset=out is None)
        cols.update(extra or {})
        raw = {k: v for k, v in images.items() if not self._transforms[k]}
        moved = _to_host(
            {
                **cols,
                **{f'image:{k}': v for k, v in raw.items()},
                **{f'snap:{k}': v for k, v in (snap or {}).items()},
            },
            b,
        )
        for k in raw:
            images[k] = moved.pop(f'image:{k}')
        if snap:
            self._write_snapshot(
                rows, {k: moved.pop(f'snap:{k}') for k in snap}
            )
        for key in self._watch:
            moved[f'variation.{key}'] = self._snapshot[key]
        for group, leaves in self._groups.items():
            moved[f'variation.{group}'] = _group_values(
                group, leaves, self._snapshot, b
            )
        if elapsed is not None:
            seconds = np.zeros(b)
            if self._infos is not None and 'render_time' in self._infos:
                seconds = self._infos['render_time'][:, 0].copy()
            seconds[idx] = elapsed / max(len(idx), 1)
            moved['render_time'] = seconds
        return moved, images

    def _merge_columns(self, cols: dict, idx, reset: bool) -> dict:
        """Columns of every env; after a reset, only the reset rows take the
        new values."""
        b = self.num_envs
        for k, v in cols.items():
            if not (torch.is_tensor(v) or isinstance(v, np.ndarray)):
                continue
            if reset and len(idx) < b and v.ndim and v.shape[0] == len(idx):
                last = self._last_columns.get(k)
                if last is None or tuple(last.shape[1:]) != tuple(v.shape[1:]):
                    last = _zeros(v, b)
                if torch.is_tensor(last):
                    full = last.clone()
                    full[torch.as_tensor(idx, device=full.device)] = (
                        torch.as_tensor(v, device=full.device)
                    )
                else:
                    full = np.array(last)
                    full[idx] = np.asarray(v)
                cols[k] = v = full
            if v.ndim and v.shape[0] == b:
                self._last_columns[k] = v
        return cols

    def _store(self, idx, cols, images, full=False, **values):
        """Write the columns of the rows ``idx`` into the info buffers."""
        cols.update(values)
        cols['step_idx'] = self._steps.copy()
        cols['id'] = self._ids.copy()
        if full or self._infos is None:
            self._infos = self._allocate(cols, images)
        for k, v in cols.items():
            if k not in self._infos:
                continue
            buf = self._infos[k]
            if isinstance(buf, list):
                for i in idx:
                    buf[i][0] = v[i]
            else:
                buf[idx, 0] = v[idx]
        rows = torch.as_tensor(idx)
        for k, v in images.items():
            if k not in self._infos:
                continue
            if torch.is_tensor(self._infos[k]):
                self._infos[k][rows, 0] = torch.as_tensor(v)
            else:
                self._infos[k][idx, 0] = v

    def _allocate(self, cols, images) -> dict[str, Any]:
        b = self.num_envs
        infos: dict[str, Any] = {}
        for k, v in cols.items():
            if v.dtype == object or v.dtype.kind in 'US':
                infos[k] = [[None] for _ in range(b)]
            else:
                infos[k] = np.empty((b, 1, *v.shape[1:]), v.dtype)
        for k, v in images.items():
            if torch.is_tensor(v):
                infos[k] = torch.empty((b, 1, *v.shape[1:]), dtype=v.dtype)
            else:
                infos[k] = np.empty((b, 1, *v.shape[1:]), v.dtype)
        if self.env_name is not None:
            infos['env_name'] = [[self.env_name] for _ in range(b)]
        return infos


__all__ = ['SnvPool', 'StateRouter', 'resize_frames', 'stack_options']
