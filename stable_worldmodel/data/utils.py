from __future__ import annotations

import json
import logging
import os
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from tqdm import tqdm

from stable_worldmodel.utils import DEFAULT_CACHE_DIR, HF_BASE_URL

if TYPE_CHECKING:
    from stable_pretraining.data.transforms import WrapTorchTransform

    from stable_worldmodel.data.dataset import Dataset


if TYPE_CHECKING:
    from stable_pretraining.data.transforms import WrapTorchTransform

    from stable_worldmodel.data.dataset import Dataset

logger = logging.getLogger(__name__)


def get_cache_dir(
    override_root: Path | None = None,
    sub_folder: str | None = None,
) -> Path:
    base = override_root
    if override_root is None:
        base = os.getenv('STABLEWM_HOME', str(DEFAULT_CACHE_DIR))

    cache_path = (
        Path(base, sub_folder) if sub_folder is not None else Path(base)
    )

    cache_path.mkdir(parents=True, exist_ok=True)
    return cache_path


def ensure_dir_exists(path: Path):
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)


def load_dataset(
    name: str,
    cache_dir: str = None,
    format: str | None = None,
    **kwargs: Any,
) -> Dataset:
    """Resolve a dataset name to a local path and dispatch to the matching
    format reader from the registry.

    Supported names:

    1. **Local path** — file or directory.
    2. **HuggingFace repo** (``<user>/<repo>``) — downloaded and cached under
       ``<cache_dir>/datasets/<user>--<repo>/``.
    3. **Format scheme** (e.g. ``lerobot://lerobot/pusht``) — passed through
       to the matching format unchanged.

    The format is auto-detected via :func:`detect_format` unless ``format`` is
    provided explicitly. To register a new format, decorate a
    :class:`~stable_worldmodel.data.format.Format` subclass with
    :func:`~stable_worldmodel.data.format.register_format`.

    Args:
        name: Local path, HF repo id, or scheme-prefixed identifier.
        cache_dir: Root cache directory. Defaults to ``STABLEWM_HOME`` or
            ``~/.stable_worldmodel``.
        format: Explicit format name (skips detection).
        **kwargs (Any): Forwarded to the format's reader.

    Returns:
        A reader instance (typically a
        :class:`~stable_worldmodel.data.dataset.Dataset` subclass).
    """
    from stable_worldmodel.data.format import (
        FORMATS,
        detect_format,
        get_format,
    )
    from stable_worldmodel.data.formats import skipped_formats_hint

    name = str(name)

    # Scheme-prefixed identifiers (e.g. lerobot://...) bypass path resolution.
    if '://' in name:
        if format is None:
            for fmt in FORMATS.values():
                if fmt.detect(name):
                    return fmt.open_reader(name, **kwargs)
            raise ValueError(
                f'No format detected for {name!r}' + skipped_formats_hint()
            )
        return get_format(format).open_reader(name, **kwargs)

    datasets_dir = get_cache_dir(cache_dir, sub_folder='datasets')
    ensure_dir_exists(datasets_dir)
    path = _resolve_dataset(name, datasets_dir)

    if format is not None:
        return get_format(format).open_reader(path, **kwargs)

    fmt = detect_format(path)
    if fmt is None:
        raise ValueError(
            f'No format detected for {path!r}; pass format= explicitly.'
            + skipped_formats_hint()
        )
    return fmt.open_reader(path, **kwargs)


def _resolve_dataset(name: str, datasets_dir: Path) -> Path:
    """Resolve *name* (local path or HF repo id) to a local path.

    Returns whatever exists on disk — file or directory. Format detection
    happens after this in :func:`load_dataset`. Local layout for cached
    datasets is a directory under ``<datasets_dir>/<name>/``; the directory
    may hold a ``foo.lance/`` table, a ``foo.h5`` file, or any other
    layout a registered format can detect.
    """
    local = Path(name)
    if not local.is_absolute():
        local = datasets_dir / local

    if local.exists():
        return local

    # HuggingFace repo: <user>/<repo>
    if '/' in name and not name.startswith(('.', '/')):
        return _resolve_dataset_hf(name, datasets_dir)

    raise FileNotFoundError(
        f'Cannot resolve {name!r}: not a local path or HF repo id.'
    )


# Suffixes we recognise on HF: a `.lance` directory (preferred) or a
# `.h5` / `.hdf5` file. Each format is downloaded in its native shape — no
# tar/zst wrapping.
_HF_FILE_SUFFIXES: tuple[str, ...] = ('.h5', '.hdf5')
_HF_DIR_SUFFIXES: tuple[str, ...] = ('.lance',)


def _hf_list_tree(repo_id: str, sub_path: str = '') -> list[dict]:
    """One HF API call: list entries at ``<repo>/tree/main/<sub_path>``."""
    suffix = f'/{sub_path}' if sub_path else ''
    api_url = f'{HF_BASE_URL}/api/datasets/{repo_id}/tree/main{suffix}'
    with urllib.request.urlopen(api_url) as resp:
        return json.loads(resp.read())


def _hf_find_dataset_entry(repo_id: str) -> dict:
    """Return the first top-level entry that looks like a dataset.

    Preference: a ``*.lance`` directory wins over an ``*.h5`` file when
    both are present, since lance is the default format.
    """
    entries = _hf_list_tree(repo_id)

    for entry in entries:
        path = entry.get('path', '')
        if entry.get('type') == 'directory' and path.endswith(
            _HF_DIR_SUFFIXES
        ):
            return entry
    for entry in entries:
        path = entry.get('path', '')
        if entry.get('type') == 'file' and path.endswith(_HF_FILE_SUFFIXES):
            return entry

    raise FileNotFoundError(
        f'No dataset found in HF repo {repo_id}: expected a top-level '
        f'`*.lance` directory or `*.h5`/`*.hdf5` file.'
    )


def _hf_walk_files(repo_id: str, sub_path: str) -> list[str]:
    """Recursively list every *file* path under ``sub_path`` on HF."""
    out: list[str] = []
    stack = [sub_path]
    while stack:
        current = stack.pop()
        for entry in _hf_list_tree(repo_id, current):
            path = entry.get('path', '')
            if entry.get('type') == 'directory':
                stack.append(path)
            else:
                out.append(path)
    return out


def _resolve_dataset_hf(repo_id: str, datasets_dir: Path) -> Path:
    """Resolve a HF repo id, downloading on first use.

    Local layout: ``<datasets_dir>/<user>--<repo>/`` — the directory is
    returned as-is and format detection picks up whatever lives inside
    (``*.lance``, ``*.h5``, …).
    """
    local_dir = datasets_dir / repo_id.replace('/', '--')

    if local_dir.is_dir() and any(local_dir.iterdir()):
        logger.info(f'Using cached dataset for {repo_id} at {local_dir}')
        return local_dir

    logger.info(f'Downloading dataset {repo_id} from HuggingFace...')
    local_dir.mkdir(parents=True, exist_ok=True)

    entry = _hf_find_dataset_entry(repo_id)
    entry_path = entry['path']

    if entry.get('type') == 'directory':
        files = _hf_walk_files(repo_id, entry_path)
        if not files:
            raise FileNotFoundError(
                f"HF repo {repo_id}: directory '{entry_path}' is empty."
            )
        for remote in tqdm(files, desc=f'Fetching {entry_path}'):
            url = f'{HF_BASE_URL}/datasets/{repo_id}/resolve/main/{remote}'
            dest = local_dir / remote
            dest.parent.mkdir(parents=True, exist_ok=True)
            _download(url, dest)
    else:
        url = f'{HF_BASE_URL}/datasets/{repo_id}/resolve/main/{entry_path}'
        dest = local_dir / entry_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f'Fetching {url}')
        _download(url, dest)

    return local_dir


def _download(url: str, dest: Path) -> None:
    """Download *url* to *dest* with a tqdm progress bar."""
    response = urllib.request.urlopen(url)
    total = int(response.headers.get('Content-Length', 0)) or None
    with (
        open(dest, 'wb') as f,
        tqdm(total=total, unit='B', unit_scale=True, desc=dest.name) as bar,
    ):
        chunk = response.read(8192)
        while chunk:
            f.write(chunk)
            bar.update(len(chunk))
            chunk = response.read(8192)


def convert(
    source: str | Path,
    dest: str | Path,
    *,
    source_format: str | None = None,
    dest_format: str = 'lance',
    cache_dir: str | None = None,
    progress: bool = True,
    **dest_kwargs: Any,
) -> None:
    """Convert a dataset from one registered format to another.

    Reads each episode from *source* and writes it through the writer of
    *dest_format*. Format detection follows the same rules as
    :func:`load_dataset` — autodetect by default, or pass ``source_format``
    explicitly. Episode-scoped data is carried through when the destination
    format supports it (``Format.supports_episode_data``) and dropped with
    a warning otherwise.

    Args:
        source (str | Path): Path or identifier accepted by :func:`load_dataset`.
        dest (str | Path): Output path for the destination writer.
        source_format: Force a source format (skips detection).
        dest_format: Registered writer name (default ``'lance'``).
        cache_dir: Forwarded to the source loader for HF/local resolution.
        progress: Show a progress bar over episodes.
        **dest_kwargs (Any): Forwarded to the destination writer.

    Example::

        from stable_worldmodel.data import convert
        convert('data.lance', 'data_video', dest_format='video')
    """
    from stable_worldmodel.data.format import EPISODE_DATA_KEY, get_format

    src = load_dataset(source, cache_dir=cache_dir, format=source_format)
    writer_cls = get_format(dest_format)

    ep_cols = list(getattr(src, 'episode_column_names', None) or [])
    carry_episode_data = bool(ep_cols)
    if carry_episode_data and not getattr(
        writer_cls, 'supports_episode_data', False
    ):
        logger.warning(
            f"convert: destination format '{dest_format}' does not support "
            f'episode data; dropping episode columns {ep_cols}.'
        )
        carry_episode_data = False

    iterator = range(len(src.lengths))
    if progress:
        iterator = tqdm(iterator, desc=f'Converting → {dest_format}')

    def episodes():
        for ep_idx in iterator:
            ep = src.load_episode(ep_idx)
            step_ep = _episode_to_step_lists(ep, int(src.lengths[ep_idx]))
            if carry_episode_data:
                extra = src.get_episode_data([ep_idx])
                step_ep[EPISODE_DATA_KEY] = {k: v[0] for k, v in extra.items()}
            yield step_ep

    with writer_cls.open_writer(dest, **dest_kwargs) as writer:
        writer.write_episodes(episodes())


def merge(
    sources,
    dest,
    *,
    dest_format: str = 'lance',
    source_formats: list[str | None] | None = None,
    mode: str = 'error',
    cache_dir: str | None = None,
    progress: bool = True,
    **dest_kwargs,
) -> None:
    """Concatenate several datasets into a single dataset.

    Episodes are read from each source in order and streamed through one
    destination writer. The writer assigns contiguous episode indices across
    all sources, so shards written independently (each starting at episode 0)
    are renumbered into a single ``0..N-1`` range automatically — a source's
    own ``episode_idx`` is stripped by the reader and never carried through.

    Schema compatibility across sources is enforced by the writer: the first
    episode fixes the schema and any later episode with different columns or
    dimensions raises a clear error before more data is written.

    Args:
        sources: Two or more paths/identifiers accepted by :func:`load_dataset`.
            Merged in the order given.
        dest: Output path for the destination writer.
        dest_format: Registered writer name (default ``'lance'``).
        source_formats: Optional per-source format overrides (skips detection);
            must align with ``sources`` when provided.
        mode: Write mode for the destination — ``'error'`` (default) refuses to
            touch an existing dataset, ``'overwrite'`` starts fresh,
            ``'append'`` extends an existing one.
        cache_dir: Forwarded to the source loader for HF/local resolution.
        progress: Show a per-source progress bar over episodes.
        **dest_kwargs: Forwarded to the destination writer.

    Example::

        from stable_worldmodel.data import merge
        merge(['shard0', 'shard1', 'shard2'], 'combined', dest_format='lance')
    """
    from stable_worldmodel.data.format import EPISODE_DATA_KEY, get_format

    sources = list(sources)
    if len(sources) < 2:
        raise ValueError('merge needs at least two source datasets')
    if source_formats is not None and len(source_formats) != len(sources):
        raise ValueError('source_formats must align with sources')

    writer_cls = get_format(dest_format)

    def _fmt(i):
        return source_formats[i] if source_formats else None

    # Pre-flight column check. Within a single writer session the schema is
    # fixed by the first episode and a later mismatch surfaces only as an
    # opaque Arrow key error, so compare column sets (per-step and
    # episode-scoped) up front to fail fast with an actionable message
    # before any data is written.
    reference = None
    ep_reference: set[str] = set()
    for i, source in enumerate(sources):
        ds = load_dataset(source, cache_dir=cache_dir, format=_fmt(i))
        cols = set(ds.column_names)
        ep_cols = set(getattr(ds, 'episode_column_names', None) or [])
        if reference is None:
            reference, ep_reference, ref_source = cols, ep_cols, source
            continue
        if cols != reference:
            missing = sorted(reference - cols)
            extra = sorted(cols - reference)
            raise ValueError(
                f'merge: column mismatch between {ref_source!r} and {source!r}: '
                f'missing {missing}; unexpected {extra}. '
                'All sources must share the same columns.'
            )
        if ep_cols != ep_reference:
            raise ValueError(
                f'merge: episode-data column mismatch between {ref_source!r} '
                f'and {source!r}: missing {sorted(ep_reference - ep_cols)}; '
                f'unexpected {sorted(ep_cols - ep_reference)}. '
                'All sources must share the same episode-data columns.'
            )

    carry_episode_data = bool(ep_reference)
    if carry_episode_data and not getattr(
        writer_cls, 'supports_episode_data', False
    ):
        logger.warning(
            f"merge: destination format '{dest_format}' does not support "
            f'episode data; dropping episode columns {sorted(ep_reference)}.'
        )
        carry_episode_data = False

    def episodes():
        for i, source in enumerate(sources):
            src = load_dataset(source, cache_dir=cache_dir, format=_fmt(i))
            iterator = range(len(src.lengths))
            if progress:
                iterator = tqdm(iterator, desc=f'Merging {source}')
            for ep_idx in iterator:
                ep = src.load_episode(ep_idx)
                step_ep = _episode_to_step_lists(ep, int(src.lengths[ep_idx]))
                if carry_episode_data:
                    extra = src.get_episode_data([ep_idx])
                    step_ep[EPISODE_DATA_KEY] = {
                        k: v[0] for k, v in extra.items()
                    }
                yield step_ep

    with writer_cls.open_writer(dest, mode=mode, **dest_kwargs) as writer:
        writer.write_episodes(episodes())


def _episode_to_step_lists(ep: dict, ep_len: int) -> dict[str, list]:
    """Adapt an episode dict from a reader to the ``{col: [step_arr, ...]}``
    shape that writers consume.

    Specifically:
      - Tensors → NumPy arrays.
      - Image arrays in ``(N, C, H, W)`` are transposed back to ``(N, H, W, C)``.
      - Image arrays in float dtypes (e.g. LeRobot's ``ToTensor``-normalised
        ``[0, 1]`` floats) are rescaled to ``uint8 [0, 255]`` so downstream
        writers (Lance JPEG encode, Video MP4 encode, HDF5 fixed-dtype
        datasets) receive a consistent display-range integer image.
      - Scalars (e.g. flattened string columns) are repeated ``ep_len`` times.
    """
    out: dict[str, list] = {}
    for col, val in ep.items():
        if isinstance(val, torch.Tensor):
            arr = val.detach().cpu().numpy()
        elif isinstance(val, np.ndarray):
            arr = val
        else:
            out[col] = [val] * ep_len
            continue

        if arr.ndim == 4 and arr.shape[1] in (1, 3):
            arr = arr.transpose(0, 2, 3, 1)

        # Float image → uint8. LeRobot's ToTensor pipeline produces float32
        # in [0, 1]; HDF5 / Lance / Video tworoom-style readers all assume
        # uint8 HxWxC. Detect by shape (3D HWC or 4D NHWC with 1/3 channels)
        # and float dtype, then clip-and-scale.
        if (
            arr.dtype.kind == 'f'
            and arr.ndim in (3, 4)
            and arr.shape[-1] in (1, 3)
        ):
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)

        out[col] = list(arr)
    return out


from stable_worldmodel.data.normalization import (  # noqa: E402
    IdentityScaler,
    PercentileScaler,
    ZScoreScaler,
    get_scaler,
)


def column_normalizer(
    dataset: Dataset, source: str, target: str, method: str = 'zscore'
) -> WrapTorchTransform:
    """Build a per-column normalizer :class:`WrapTorchTransform` from dataset stats.

    Args:
        dataset (Dataset): A dataset exposing ``get_col_data(col)`` returning
            an array.
        source: Column name to read.
        target: Column name to write.
        method: One of ``'zscore'`` (default), ``'percentile'``, or ``'none'``.
            ``'none'`` returns a pass-through identity transform so call sites
            can stay uniform.

    Returns:
        A picklable :class:`WrapTorchTransform` wrapping a fitted scaler.
    """
    # Lazy import — stable_pretraining is a training-only dep.
    from stable_pretraining.data.transforms import WrapTorchTransform

    scaler = get_scaler(method)
    if method != 'none':
        data = np.array(dataset.get_col_data(source))
        scaler.fit(data)
    return WrapTorchTransform(scaler, source=source, target=target)


__all__ = [
    'load_dataset',
    'convert',
    'merge',
    'get_cache_dir',
    'ensure_dir_exists',
    'IdentityScaler',
    'PercentileScaler',
    'ZScoreScaler',
    'column_normalizer',
    'get_scaler',
]
