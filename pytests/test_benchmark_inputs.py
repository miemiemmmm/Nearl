"""Check CUDA benchmark inputs even on a CPU-only installation."""

import logging
import runpy
from pathlib import Path

import numpy as np
import pytest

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
    # Load production imports before replacing the lazy query dependency.
    script = Path(__file__).parents[1] / "benchmarks/multichannel.py"
    bench = runpy.run_path(str(script))
    monkeypatch.setitem(
        sys.modules, "nearl._shared", SimpleNamespace(window_rows=window_rows)
    )
    traj = SimpleNamespace(top=None, xyz=None)
    bench["query"]([1, 2], traj, [3, 4])
    assert seen == [(3, 1), (3, 2), (4, 1), (4, 2)]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_pipeline_probe_rejects_nonfinite_before_dump(tmp_path, monkeypatch, value):
    from argparse import Namespace

    script = Path(__file__).parents[1] / "benchmarks/multichannel.py"
    bench = runpy.run_path(str(script))
    monkeypatch.setattr(bench["Feature"], "_topology_cache", {})

    monkeypatch.setattr(logging.getLogger("nearl.features"), "disabled", True)
    monkeypatch.setattr(commands, "init_context", lambda: None)
    monkeypatch.setattr(
        commands, "density_flow", lambda *_: np.full((8, 8, 8), value, np.float32)
    )
    args = Namespace(dusk=None, sites=1, dims=8, channels=1, pipeline=True)
    with pytest.raises(ValueError, match="Non-finite grid for mass before HDF5"):
        bench["measure"](args, tmp_path / "output.h5")


def test_pipeline_probe_writes_finite_grids(tmp_path, monkeypatch):
    from argparse import Namespace

    script = Path(__file__).parents[1] / "benchmarks/multichannel.py"
    bench = runpy.run_path(str(script))
    monkeypatch.setattr(bench["Feature"], "_topology_cache", {})
    monkeypatch.setattr(commands, "init_context", lambda: None)
    monkeypatch.setattr(
        commands, "density_flow", lambda *_: np.ones((8, 8, 8), np.float32)
    )
    args = Namespace(dusk=None, sites=2, dims=8, channels=2, pipeline=True)
    row = bench["measure"](args, tmp_path / "output.h5")
    assert row["output_bytes"] > 0
    assert row["observers"] == 2


def test_report_records_query_threads(monkeypatch, tmp_path):
    import json
    import sys

    script = Path(__file__).parents[1] / "benchmarks/multichannel.py"
    bench = runpy.run_path(str(script))
    output = tmp_path / "report.json"
    monkeypatch.setattr(bench["Feature"], "_topology_cache", {})
    monkeypatch.setenv("NEARL_QUERY_THREADS", "4")
    monkeypatch.setitem(bench["main"].__globals__, "command", lambda *args: "")
    monkeypatch.setattr(
        sys,
        "argv",
        [str(script), "--sites", "1", "--repeats", "1", "--output", str(output)],
    )
    logger = logging.getLogger("nearl")
    previous = logger.level
    try:
        bench["main"]()
    finally:
        logger.setLevel(previous)
    assert json.loads(output.read_text())["env"]["NEARL_QUERY_THREADS"] == "4"


def test_dataset_benchmark_external_labels(tmp_path, monkeypatch, capsys):
    """Only indexed inputs need an affinity table, resolved before any output."""
    import sys

    script = Path(__file__).parents[1] / "scripts/benchmark_dataset.py"
    parse = runpy.run_path(str(script))["parser"]
    monkeypatch.chdir(tmp_path)
    base = [str(script), "-f", "inputs.txt", "-o", ".", "-t", "pdf"]
    monkeypatch.setattr(sys, "argv", [*base, "--trajlist_format", "paired"])
    assert parse().trajlist_format == "paired"

    indexed = [*base, "-m", "database"]
    for extra in ([], ["--baseline_map", "missing.csv"]):
        monkeypatch.setattr(sys, "argv", [*indexed, *extra])
        with pytest.raises(SystemExit) as exc:
            parse()
        assert exc.value.code == 2
        assert "--baseline_map" in capsys.readouterr().err

    table = tmp_path / "labels.csv"
    table.write_text("pdbcode,pK\n1abc,6.0\n")
    monkeypatch.setattr(sys, "argv", [*indexed, "--baseline_map", str(table)])
    assert parse().baseline_map == str(table)

    # A user-provided copy at the old relative path still works.
    legacy = Path("data/PDBBind_general_v2020.csv")
    legacy.parent.mkdir()
    table.rename(legacy)
    monkeypatch.setattr(sys, "argv", indexed)
    assert Path(parse().baseline_map) == legacy
