"""Dataset reuse must retain the existing HDF5 layout and append semantics."""

import h5py
import numpy as np
import pytest

from nearl.features import Mass
from nearl.utils import append_hdf_data


@pytest.mark.parametrize("compressed", [False, True])
def test_dump_reuses_dataset_and_resets_on_close(tmp_path, compressed):
    path = str(tmp_path / "grids.h5")
    feat = Mass(dims=[2, 3, 4], outfile=path, outkey="mass")
    if compressed:
        feat.hdf_compress_level = 1
        feat.hdf_dump_opts = dict(compression="gzip", compression_opts=1)
    grid = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    try:
        feat.dump(grid)
        first = feat._dataset
        if h5py.version.version_tuple[:2] >= (3, 8):
            assert first is not None
        feat.dump(grid + 1)
        assert feat._dataset is first
        feat.outkey = "other"
        feat.dump(grid + 2)
        feat.outkey = "mass"
        feat.dump(grid + 3)
    finally:
        feat.close()
    assert not first and feat._dataset is None
    feat.dump(grid + 4)
    feat.close()
    with h5py.File(path) as hdf:
        ds = hdf["mass"]
        assert ds.chunks == (1, 2, 3, 4)
        assert ds.maxshape == (None, 2, 3, 4)
        assert ds.compression == ("gzip" if compressed else None)
        np.testing.assert_array_equal(
            ds[:], np.stack([grid + i for i in (0, 1, 3, 4)]), strict=True
        )
        np.testing.assert_array_equal(hdf["other"][:], [grid + 2])


def test_append_after_interleaved_writes_and_unlink(tmp_path):
    path = str(tmp_path / "rows.h5")
    feat = Mass(outfile=path, outkey="x", outshape=(None, 2))
    try:
        feat.dump(np.array([1, 2]))
        handle = feat._hdf_handle()
        assert (
            append_hdf_data(handle, "x", np.array([[3, 4]]), np.float32, (None, 2))
            is None
        )
        feat.dump(np.array([5, 6]))
        np.testing.assert_array_equal(handle["x"][:], np.arange(1, 7).reshape(3, 2))
        del handle["x"]
        feat.dump(np.array([7, 8]))
        np.testing.assert_array_equal(handle["x"][:], [[7, 8]])
    finally:
        feat.close()


def test_append_only_writes_its_reserved_rows(tmp_path, monkeypatch):
    with h5py.File(tmp_path / "interleaved.h5", "w") as hdf:

        def append(n):
            append_hdf_data(hdf, "x", np.array([[n]]), np.float32, (None, 1))

        append(1)
        resize = h5py.Dataset.resize

        def interleave(dataset, *args, **kwargs):
            resize(dataset, *args, **kwargs)
            monkeypatch.setattr(h5py.Dataset, "resize", resize)
            append(3)

        monkeypatch.setattr(h5py.Dataset, "resize", interleave)
        append(2)
        np.testing.assert_array_equal(hdf["x"][:, 0], [1, 2, 3])


def test_nested_key_unlinked_through_alias(tmp_path):
    feat = Mass(outfile=str(tmp_path / "alias.h5"), outkey="g2/x", dims=[1, 1, 1])
    try:
        hdf = feat._hdf_handle()
        hdf["g2"] = hdf.create_group("g1")
        feat.dump(np.ones((1, 1, 1)))
        del hdf["g1/x"]
        feat.dump(np.full((1, 1, 1), 2))
        assert hdf["g2/x"][0, 0, 0, 0] == 2
    finally:
        feat.close()


def test_writer_avoids_retaining_full_grid_chunks(tmp_path):
    feat = Mass(outfile=str(tmp_path / "big.h5"), outkey="x", dims=[64] * 3)
    try:
        feat.dump(np.ones((64,) * 3))
        if h5py.version.version_tuple[:2] < (3, 8):
            assert feat._dataset is None
        else:
            assert feat._dataset.id.get_access_plist().get_chunk_cache()[1] < 64**3 * 4
    finally:
        feat.close()


@pytest.mark.parametrize("replace", [False, True])
def test_root_alias_cannot_redirect_appends(tmp_path, replace):
    feat = Mass(outfile=str(tmp_path / "alias.h5"), outkey="x", dims=[1] * 3)
    try:
        hdf = feat._hdf_handle()
        hdf["alias"] = hdf["/"]
        feat.dump(np.ones((1, 1, 1)))
        hdf["old"] = hdf["x"]
        del hdf["alias/x"]
        if replace:
            hdf.create_dataset(
                "x",
                data=np.full((1, 1, 1, 1), 2.0, np.float32),
                maxshape=(None, 1, 1, 1),
            )
        feat.dump(np.full((1, 1, 1), 3))
        np.testing.assert_array_equal(hdf["x"][:, 0, 0, 0], [2, 3] if replace else [3])
        np.testing.assert_array_equal(hdf["old"][:, 0, 0, 0], [1])
    finally:
        feat.close()


def test_legacy_h5py_grid_output(tmp_path, monkeypatch):
    create = h5py.Group.create_dataset

    def legacy(self, *args, **kwargs):
        assert "rdcc_nbytes" not in kwargs
        return create(self, *args, **kwargs)

    monkeypatch.setattr(h5py.version, "version_tuple", (3, 7, 0))
    monkeypatch.setattr(h5py.Group, "create_dataset", legacy)
    feat = Mass(outfile=str(tmp_path / "legacy.h5"), outkey="x", dims=[1] * 3)
    try:
        for i in range(2):
            feat.dump(np.full((1, 1, 1), i))
        np.testing.assert_array_equal(feat._hdf_handle()["x"][:, 0, 0, 0], [0, 1])
    finally:
        feat.close()
