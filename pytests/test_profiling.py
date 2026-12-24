"""Profiling must preserve pipeline payloads, errors and existing outputs."""

import contextlib
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_ranges(tmp_path):
    # Import-time decorators need fresh interpreters. A recording NVTX stand-in
    # keeps this test runnable on CPU-only CI without the optional package.
    for mode in ("0", "1"):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import runpy; runpy.run_path('pytests/test_profiling.py')['_exercise']()",
                mode,
                str(tmp_path / mode),
            ],
            cwd=ROOT,
            env=dict(os.environ, NEARL_NVTX=mode),
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
    assert (tmp_path / "0").read_bytes() == (tmp_path / "1").read_bytes()


@pytest.fixture
def profile():
    return runpy.run_path(str(ROOT / "benchmarks/profiling_nvtx.py"))[
        "profile_under_nsys"
    ]


@pytest.mark.parametrize("filename", ["sample.h5", "trace.nsys-rep", "trace.sqlite"])
def test_profile_preserves_outputs(profile, tmp_path, filename):
    target = tmp_path / filename
    target.write_bytes(b"existing data")
    args = SimpleNamespace(outfile=tmp_path / "sample.h5", report=tmp_path / "trace")
    with patch("subprocess.run") as run, pytest.raises(FileExistsError):
        profile(args)
    run.assert_not_called()
    assert target.read_bytes() == b"existing data"


def test_failed_stats_report_propagates(profile, tmp_path):
    args = SimpleNamespace(
        outfile=tmp_path / "sample.h5", report=tmp_path / "trace", cpu_sampling=False
    )

    def run(cmd, **kwargs):
        if cmd[1] == "stats" and kwargs.get("check"):
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0)

    with patch("subprocess.run", run), pytest.raises(subprocess.CalledProcessError):
        profile(args)


def _exercise():
    events = []
    payloads = []

    class Record(contextlib.ContextDecorator):
        def __init__(self, message, category, color, domain):
            assert domain == "nearl"
            self.message = message

        def __enter__(self):
            events.append(("enter", self.message))

        def __exit__(self, *exc):
            events.append(("exit", self.message))

    sys.modules["nvtx"] = SimpleNamespace(enabled=lambda: True, annotate=Record)
    pipeline = runpy.run_path("pytests/test_multiproducer_parity.py")
    from nearl.profiling import NVTX_AVAILABLE, nvtx_range

    assert bool(int(sys.argv[1])) == NVTX_AVAILABLE
    for threads in (1, 2):
        payloads.append(pipeline["_normalize"](pipeline["_run"](threads)))
    try:
        with nvtx_range("error", category="query"):
            raise ValueError("sample failed")
    except ValueError as exc:
        assert str(exc) == "sample failed"
    else:
        raise AssertionError("range swallowed an exception")

    if NVTX_AVAILABLE:
        from collections import Counter

        starts = Counter(label for event, label in events if event == "enter")
        assert starts == Counter(label for event, label in events if event == "exit")
        assert starts["query"] == 2 * pipeline["EXPECTED_TASKS"]
        assert starts["error"] == 1
        assert all(
            starts[key] for key in ("producer.put", "consumer.get", "writer.dump")
        )
    else:
        assert not events
    Path(sys.argv[2]).write_text(repr(payloads))
