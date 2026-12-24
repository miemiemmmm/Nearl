"""Profiling must preserve pipeline payloads, errors and existing outputs."""

import contextlib
import os
import runpy
import subprocess
import sys
import threading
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
            timeout=60,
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
            events.append((threading.current_thread(), "enter", self.message))

        def __exit__(self, *exc):
            events.append((threading.current_thread(), "exit", self.message))

    sys.modules["nvtx"] = SimpleNamespace(enabled=lambda: True, annotate=Record)
    pipeline = runpy.run_path("pytests/test_multiproducer_parity.py")
    from nearl.profiling import NVTX_AVAILABLE, nvtx_range

    assert bool(int(sys.argv[1])) == NVTX_AVAILABLE
    for threads in (1, 2):
        payloads.append(pipeline["_normalize"](pipeline["_run"](threads)))
    if not NVTX_AVAILABLE:
        assert nvtx_range("off", category="query")(_exercise) is _exercise
        assert not events

    assert sum(event == "enter" and label == "query" for _, event, label in events) == (
        2 * pipeline["EXPECTED_TASKS"] if NVTX_AVAILABLE else 0
    )
    for threads in (1, 2):
        for method in ("query", "run", "dump"):
            with (
                patch.object(
                    pipeline["_FakeFeature"], method, side_effect=ValueError(method)
                ),
                pytest.raises(ValueError, match=method),
            ):
                pipeline["_run"](threads)

    if NVTX_AVAILABLE:
        stacks = {}
        labels = set()
        for thread, event, label in events:
            stack = stacks.setdefault(thread, [])
            if event == "enter":
                stack.append(label)
                labels.add(label)
            else:
                assert stack.pop() == label
        assert not any(stacks.values())
        assert {
            "producer.put",
            "consumer.get",
            "writer.dump",
            "features.close",
            "producers.join",
            "writer.close",
        } <= labels
    else:
        assert not events
    Path(sys.argv[2]).write_text(repr(payloads))


def test_unique_defaults_and_missing_nsys(tmp_path, monkeypatch):
    script = runpy.run_path(str(ROOT / "benchmarks/profiling_nvtx.py"))
    monkeypatch.delenv(script["CHILD_ENV"], raising=False)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr(sys, "argv", ["profile"])
    with pytest.raises(SystemExit, match="2"):
        script["parse_args"]()
    monkeypatch.setattr(sys, "argv", ["profile", "--no-nsys"])
    first, second = script["parse_args"](), script["parse_args"]()
    assert first.outfile != second.outfile
    assert Path(first.outfile).parent.is_dir()


def test_explicit_tracing_warns_without_nvtx(monkeypatch):
    monkeypatch.setenv("NEARL_NVTX", "1")
    monkeypatch.setitem(sys.modules, "nvtx", None)
    with pytest.warns(RuntimeWarning, match="nvtx is missing"):
        module = runpy.run_path(str(ROOT / "nearl/profiling.py"))
    assert not module["NVTX_AVAILABLE"]


def test_reports_share_one_sqlite_export(profile, tmp_path):
    args = SimpleNamespace(
        outfile=tmp_path / "sample.h5", report=tmp_path / "trace", cpu_sampling=False
    )
    with patch(
        "subprocess.run", return_value=subprocess.CompletedProcess([], 0)
    ) as run:
        assert profile(args) == 0
    capture, stats = run.call_args_list
    command = capture.args[0]
    assert command[command.index("--outfile") + 1] == str(args.outfile)
    assert stats.args[0] == [
        "nsys",
        "stats",
        "--report",
        "nvtx_pushpop_sum,nvtx_gpu_proj_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum",
        str(args.report) + ".nsys-rep",
    ]
