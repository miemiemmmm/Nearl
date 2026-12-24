"""Check CUDA benchmark inputs even on a CPU-only installation."""

import runpy
from pathlib import Path

import numpy as np

from nearl import commands


def test_observer_benchmark_weights(monkeypatch):
    def observe(coords, weights, dims, *_args):
        assert coords.shape == (50, 300, 3)
        assert weights.shape == (coords.shape[0] * coords.shape[1],)
        return np.zeros(dims, dtype=np.float32)

    monkeypatch.setattr(commands, "marching_observer", observe)
    script = Path(__file__).parents[1] / "benchmarks/test_benchmark.py"
    state = np.random.get_state()
    try:
        runpy.run_path(str(script))["test_benchmark_marching_observer"](lambda fn: fn())
    finally:
        np.random.set_state(state)


def test_synthetic_channels(tmp_path, monkeypatch):
    from argparse import Namespace

    script = Path(__file__).parents[1] / "benchmarks/multichannel.py"
    bench = runpy.run_path(str(script))
    monkeypatch.setattr(bench["Feature"], "_topology_cache", {})
    args = Namespace(dusk=None, sites=2, dims=8, channels=8, pipeline=False)
    row = bench["measure"](args, tmp_path / "unused.h5")
    assert (row["frames"], row["atoms"], row["observers"]) == (33, 1728, 2)
    assert row["query_s"] > 0
    assert row["warm_cache_s"] > 0
    assert row["cold_cache_s"] > 0
    assert row["coordinate_dtype"] == "float32"
    args.float64 = True
    row = bench["measure"](args, tmp_path / "unused.h5")
    assert row["coordinate_dtype"] == "float64"


def test_host_probe_consumes_shared_queries(monkeypatch):
    import sys
    from types import SimpleNamespace

    seen = []

    def window_rows(features, top, frames, centers):
        for center in centers:
            yield (seen.append((center, f)) for f in features)

    monkeypatch.setenv("NEARL_SHARED_QUERY", "1")
    monkeypatch.setitem(
        sys.modules, "nearl._shared", SimpleNamespace(window_rows=window_rows)
    )
    script = Path(__file__).parents[1] / "benchmarks/multichannel.py"
    bench = runpy.run_path(str(script))
    traj = SimpleNamespace(top=None, xyz=None)
    bench["query"]([1, 2], traj, [3, 4])
    assert seen == [(3, 1), (3, 2), (4, 1), (4, 2)]


def test_pipeline_probe_rejects_replaced_nans(tmp_path, monkeypatch):
    from argparse import Namespace

    import pytest

    script = Path(__file__).parents[1] / "benchmarks/multichannel.py"
    bench = runpy.run_path(str(script))
    monkeypatch.setattr(bench["Feature"], "_topology_cache", {})

    def simulate_run(engine):
        engine.FEATURESPACE[0].dump(np.full((8, 8, 8), np.nan, np.float32))

    monkeypatch.setattr(bench["Featurizer"], "run", simulate_run)
    args = Namespace(dusk=None, sites=1, dims=8, channels=1, pipeline=True)
    with pytest.raises(ValueError, match="NaN"):
        bench["measure"](args, tmp_path / "output.h5")
