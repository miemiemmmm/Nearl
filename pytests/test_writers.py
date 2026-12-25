"""Output contracts independent of the CUDA extension."""

import threading
from contextlib import closing
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from nearl.features import Feature
from nearl.featurizer import Featurizer
from nearl.io import BaseWriter, HDF5Writer, MemoryWriter, NullWriter, TrajectoryLoader


class Traj:
    def __init__(self, path, *args, **kwargs):
        self.identity = self.traj_file = path
        self.top = SimpleNamespace(offset=int(path) * 100)
        self.n_atoms = 1
        self.n_frames = 4
        self.xyz = np.zeros((4, 1, 3))
        self.xyz[:, 0, 0] = np.arange(4)


class Channel(Feature):
    def cache(self, trajectory):
        self.offset = trajectory.top.offset

    def query(self, top, frames, focus):
        return (self.offset + frames[0, 0, 0] * 10 + focus[0],)

    def run(self, value):
        if self.outkey == "label":
            return np.float64(value)
        # Reuse a scratch array. Outputs must be snapshotted before the next run.
        if not hasattr(self, "scratch"):
            self.scratch = np.empty((2, 3, 4), np.float32)
        self.scratch.fill(-value)
        return self.scratch


def engine(writer, threads=1, focus=True):
    e = Featurizer(
        dict(
            dimensions=[2, 3, 4],
            spacing=1,
            cutoff=1,
            time_window=2,
            producer_threads=threads,
            prefetch_capacity=1,
            writer_capacity=1,
            device_context=False,
        ),
        writer=writer,
    )
    e.register_features(
        [Channel(outkey="label", outshape=(None,)), Channel(outkey="grid")]
    )
    if focus:
        e.register_focus(np.array([[0, 0, 0], [1, 0, 0]], np.float32), "absolute")
    e.register_trajloader(
        TrajectoryLoader([("0",), ("1",)], trajtype=Traj, trajids=["0", "1"])
    )
    return e


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("focus", [True, False])
def test_memory_writer(threads, focus):
    writer = MemoryWriter(batch_size=3)
    e = engine(writer, threads, focus)
    e.run()
    n = 8 if focus else 4
    assert [len(b.sample_ids) for b in writer.batches] == (
        [3, 3, 2] if focus else [3, 1]
    )
    assert writer["grid"].shape == (n, 2, 3, 4)
    assert writer["label"].dtype == np.float64
    np.testing.assert_array_equal(writer["grid"][:, 0, 0, 0], -writer["label"])
    np.testing.assert_array_equal(
        np.concatenate([b.sample_ids for b in writer.batches]), np.arange(n)
    )
    for batch in writer.batches:
        values = (
            batch.trajectory_ids * 100
            + batch.frame_indices * 10
            + np.maximum(0, batch.observer_indices)
        )
        np.testing.assert_array_equal(batch["label"], values)
    expected = [
        s + f + i for s in (0, 100) for f in (0, 20) for i in range(2 if focus else 1)
    ]
    assert sorted(writer["label"]) == expected
    e.run()
    assert len(writer["label"]) == n


def test_stream_early_exit_and_error():
    w = MemoryWriter(batch_size=1)
    with closing(engine(w, 2).iter_batches()) as it:
        batch = next(it)
    assert batch["grid"].shape == (1, 2, 3, 4)
    assert not w.batches
    assert not any(
        t.name.startswith("nearl-cpu-producer") for t in threading.enumerate()
    )

    class Failed(BaseWriter):
        closed = False

        def write_batch(self, batch):
            raise OSError("writer failed")

        def close(self):
            self.closed = True

    failed = Failed(batch_size=1)
    with pytest.raises(OSError, match="writer failed"):
        engine(failed, 2).run()
    assert failed.closed
    engine(NullWriter(batch_size=2)).run()


@pytest.mark.parametrize("preallocate", [False, True])
def test_hdf_writer_append(tmp_path, preallocate):
    path = tmp_path / "test.h5"
    w = HDF5Writer(path, batch_size=3, preallocate=preallocate, compression="gzip")
    e = engine(w, 2)
    for count in (8, 16):
        e.run()
        with h5py.File(path) as h:
            assert h["grid"].shape == (count, 2, 3, 4)
            assert h["grid"].dtype == np.float32
            assert h["grid"].chunks == (1, 2, 3, 4)
            assert h["grid"].compression == "gzip"
            assert "featurizer_parms" in h
            np.testing.assert_array_equal(h["label"][:], -h["grid"][:, 0, 0, 0])
            assert sorted(h["label"][:]) == sorted(
                [0, 1, 20, 21, 100, 101, 120, 121] * (count // 8)
            )


def test_hdf_custom_dump_fallback(tmp_path, monkeypatch):
    e = engine(HDF5Writer(tmp_path / "fallback.h5"))
    seen = []
    monkeypatch.setattr(Channel, "dump", lambda self, r: seen.append(self.outkey))
    e.run()
    assert seen == ["label", "grid"] * 8


def test_hdf_limits_batch_bytes_and_preserves_nan_row_semantics(tmp_path, monkeypatch):
    sizes = []
    writer = HDF5Writer(tmp_path / "finite.h5", batch_size=32, max_batch_bytes=210)
    write = writer.write_batch

    def track(batch):
        sizes.append(len(batch.sample_ids))
        batch["grid"][0, 0, 0, 0] = np.nan
        batch["grid"][1, 0, 0, 0] = np.inf
        write(batch)

    monkeypatch.setattr(writer, "write_batch", track)
    engine(writer).run()
    assert sizes == [2] * 4
    with h5py.File(writer.outfile) as h:
        assert (h["grid"][::2, 0, 0, 0] == 0).all()
        assert np.isinf(h["grid"][1::2, 0, 0, 0]).all()


def test_hdf_rollback_failed_batch(tmp_path, monkeypatch):
    path = tmp_path / "interrupted.h5"
    writer = HDF5Writer(path, batch_size=3, preallocate=True)
    e = engine(writer)
    write = h5py.Dataset.__setitem__

    def fail(ds, key, value):
        if ds.name == "/grid" and key.start == 3:
            raise OSError("no space")
        write(ds, key, value)

    monkeypatch.setattr(h5py.Dataset, "__setitem__", fail)
    with pytest.raises(OSError, match="no space"):
        e.run()
    with h5py.File(path) as h:
        assert len(h["grid"]) == len(h["label"]) == 3
        np.testing.assert_array_equal(h["label"][:], -h["grid"][:, 0, 0, 0])


def test_reject_overlapping_streams_before_reset():
    w = MemoryWriter(batch_size=1)
    e = engine(w)
    with closing(e.iter_batches()) as stream:
        first = next(stream)
        with (
            pytest.raises(RuntimeError, match="active"),
            closing(e.iter_batches()) as second,
        ):
            next(second)
        with pytest.raises(RuntimeError, match="active"):
            e.run()
        assert next(stream)["label"][0] == first["label"][0] + 1
    e.run()


def test_hdf_mixed_scalar_types(tmp_path, monkeypatch):
    w = HDF5Writer(tmp_path / "scalar.h5")
    run = Channel.run

    def varied(self, value):
        if self.outkey == "label":
            return 0 if value == 0 else float(value) + 0.5
        return run(self, value)

    monkeypatch.setattr(Channel, "run", varied)
    engine(w).run()
    with h5py.File(w.outfile) as h:
        np.testing.assert_array_equal(h["label"][:2], [0, 1.5])


def test_failure_flushes_only_complete_samples(monkeypatch):
    w = MemoryWriter(batch_size=16)
    run = Channel.query

    def fail(self, *args):
        if self.outkey == "grid" and self.offset == 100:
            raise RuntimeError("interrupted sample")
        return run(self, *args)

    monkeypatch.setattr(Channel, "query", fail)
    with pytest.raises(RuntimeError, match="interrupted sample"):
        engine(w).run()
    np.testing.assert_array_equal(w["label"], [0, 1, 20, 21])


def test_reject_unaligned_existing_datasets(tmp_path):
    writer = HDF5Writer(tmp_path / "unequal.h5")
    with h5py.File(writer.outfile, "w") as h:
        h.create_dataset("label", data=np.array([5], np.float32), maxshape=(None,))
    with pytest.raises(ValueError, match="not aligned"):
        engine(writer).run()
    with h5py.File(writer.outfile) as h:
        assert "grid" not in h
        np.testing.assert_array_equal(h["label"][:], [5])


def test_batch_options_and_residue_mode(tmp_path):
    with pytest.raises(ValueError, match="batch_size"):
        MemoryWriter(0)
    with pytest.raises(ValueError, match="destination"):
        Featurizer({"outfile": str(tmp_path / "x")}, writer=MemoryWriter())
    with pytest.raises(ValueError, match="loop_by_residue"):
        engine(NullWriter()).loop_by_residue("single")


@pytest.mark.parametrize("values", [(8.0, 12.0), (12.0, 8.0)])
@pytest.mark.parametrize("device", [False, True])
def test_stepping_crosses_clamp(values, device):
    from nearl.features import LabelStepping

    class Step(LabelStepping):
        def __init__(self):
            Feature.__init__(self, outkey="step", outshape=(None,))

        def cache(self, trajectory):
            self.base_value = np.float64(values[int(trajectory.identity)])

    if device:
        from nearl.io import DLPackWriter

        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        writer = DLPackWriter(batch_size=3)
    else:
        writer = MemoryWriter(batch_size=3)
    e = engine(writer)
    e.register_feature(Step())
    e.run()
    labels = writer["step"]
    if device:
        labels = labels.cpu().numpy()
    assert labels.dtype == np.float64
    np.testing.assert_array_equal(
        labels, np.repeat([min(v // 2, 5) for v in values], 4)
    )


def test_hdf_pre38_dataset_options(tmp_path, monkeypatch):
    create = h5py.Group.create_dataset

    def legacy(group, name, *args, **kwargs):
        assert "rdcc_nbytes" not in kwargs
        return create(group, name, *args, **kwargs)

    monkeypatch.setattr(h5py.version, "version_tuple", (3, 7, 0))
    monkeypatch.setattr(h5py.Group, "create_dataset", legacy)
    engine(HDF5Writer(tmp_path / "legacy.h5")).run()


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_hdf_nonfinite_repair_before_cast(tmp_path, dtype, monkeypatch):
    writer = HDF5Writer(tmp_path / "nonfinite.h5")
    e = engine(writer)
    grid = np.zeros((2, 3, 4), dtype=dtype)
    grid[0, 0, :3] = [np.nan, np.inf, -np.inf]
    monkeypatch.setattr(e.FEATURESPACE[1], "run", lambda value: grid)
    with np.errstate(over="ignore"):
        expected = np.nan_to_num(grid).astype(np.float32)
        e.run()
    with h5py.File(writer.outfile) as h:
        np.testing.assert_array_equal(h["grid"][0], expected)
    assert np.isnan(grid[0, 0, 0])


def test_hdf_explicit_gzip_uses_feature_level(tmp_path):
    writer = HDF5Writer(tmp_path / "gzip.h5", compression="gzip")
    e = engine(writer)
    e.FEATURESPACE[1].hdf_compress_level = 9
    e.run()
    with h5py.File(writer.outfile) as h:
        assert h["grid"].compression_opts == 9


def test_stream_failure_yields_only_complete_samples(monkeypatch):
    writer = MemoryWriter(batch_size=3)
    e = engine(writer)

    def fail(value):
        if value >= 100:
            raise RuntimeError("interrupted grid")
        return np.full((2, 3, 4), -value)

    monkeypatch.setattr(e.FEATURESPACE[1], "run", fail)
    with closing(e.iter_batches()) as stream:
        first = next(stream)
        tail = next(stream)
        np.testing.assert_array_equal(first.sample_ids, [0, 1, 2])
        np.testing.assert_array_equal(tail.sample_ids, [3])
        np.testing.assert_array_equal(tail["label"], [21])
        np.testing.assert_array_equal(tail["grid"], -21)
        with pytest.raises(RuntimeError, match="interrupted grid"):
            next(stream)
    assert not writer.batches
