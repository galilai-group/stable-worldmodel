import multiprocessing as mp
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import pytest


def _block_extras():
    sys.modules['h5py'] = sys.modules['lancedb'] = None


def _load_dataset(name, cache_dir):
    from stable_worldmodel.data import load_dataset

    load_dataset(name, cache_dir=cache_dir)


@pytest.fixture(scope='module')
def worker():
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=mp.get_context('spawn'),
        initializer=_block_extras,
    ) as pool:
        yield pool


@pytest.mark.parametrize(
    'name',
    ['owner--demo/data.h5', 'owner/demo', 'data.lance', 's3://bucket/data.h5'],
)
def test_load_dataset_reports_skipped_formats(name, tmp_path, worker):
    cached = tmp_path / 'datasets' / 'owner--demo'
    cached.mkdir(parents=True)
    (cached / 'data.h5').touch()
    (tmp_path / 'datasets' / 'data.lance').mkdir()

    with pytest.raises(ValueError, match='No format detected') as err:
        worker.submit(_load_dataset, name, tmp_path).result()
    message = str(err.value)
    assert re.search(
        r'hdf5: .*h5py.*pip install "stable-worldmodel\[format\]"', message
    )
    assert re.search(
        r'lance: .*lancedb.*pip install "stable-worldmodel\[data\]"', message
    )


@pytest.mark.parametrize('errors', [{}, {'video': 'earlier import failed'}])
def test_load_dataset_omits_available_formats(monkeypatch, errors):
    from stable_worldmodel.data import formats, load_dataset

    monkeypatch.setattr(formats, '_IMPORT_ERRORS', errors)
    with pytest.raises(ValueError) as err:
        load_dataset('s3://bucket/unknown')
    assert str(err.value) == "No format detected for 's3://bucket/unknown'"


@pytest.mark.parametrize(
    'name, error',
    [
        ('hdf5', ImportError('incompatible plugin')),
        ('custom', ModuleNotFoundError('missing module')),
    ],
)
def test_import_error_without_install_hint(name, error):
    from stable_worldmodel.data.formats import _import_error_detail

    assert _import_error_detail(name, error) == str(error)
