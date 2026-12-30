"""Regression contract for sharing spatial queries and batching feature channels."""

from collections import defaultdict
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from nearl.features import DensityFlow, Feature, MarchingObservers
from nearl.featurizer import Featurizer
from nearl.io.trajloader import TrajectoryLoader

FOCI = np.array([[0, 0, 0], [3, -1, 1]], dtype=np.float32)
# With padding 1 the faces at +/-5 are excluded. The second frame is
# empty at the first focus. Atom 1 can return through residue expansion.
XYZ = np.array(
    [
        [[0, 0, 0], [-5, 0, 0], [1, -1, 2], [0, 5, 0], [0, 0, 4.5]],
        [[6, 0, 0], [7, 0, 0], [5, 1, 1], [0, 0, -5], [0, -6, 0]],
        [[-2, 1, 0], [2, 1, 0], [9, 0, 0], [0, 1, -1], [1, 1, 1]],
    ],
    dtype=np.float32,
)
XYZ = np.concatenate([XYZ, XYZ[::-1] + np.array([1, 0, -1])]).astype(np.float32)
ELEMENTS = {"a": [6, 8, 7, 1, 16], "b": [8, 6, 1, 16, 7]}
RESIDS = {"a": [0, 0, 1, 1, 2], "b": [0, 1, 1, 2, 2]}


class _Trajectory:
    def __init__(self, traj_file, top_file, **kwargs):
        self.identity = self.traj_file = traj_file
        self.top_file = top_file
        self.xyz = XYZ.copy()
        self.n_frames, self.n_atoms = self.xyz.shape[:2]
        atoms = [
            SimpleNamespace(index=i, resid=r, atomic_number=z)
            for i, (r, z) in enumerate(zip(RESIDS[traj_file], ELEMENTS[traj_file]))
        ]
        self.top = SimpleNamespace(n_atoms=self.n_atoms, atoms=atoms)


def _channels():
    channels = {
        "element": DensityFlow(weight_type="atomic_number"),
        "carbon": DensityFlow(weight_type="atom_type", element_type=6),
        "oxygen": DensityFlow(weight_type="atom_type", element_type=8),
        "index": DensityFlow(weight_type="atomic_id", agg="max"),
        "observer": MarchingObservers(
            weight_type="atomic_number", obs="cumulative_weight"
        ),
        "selected": DensityFlow(weight_type="atomic_number", selection=[0, 2]),
        "expanded": DensityFlow(
            weight_type="atomic_number", selection=[0, 2], byres=True
        ),
        "tight": DensityFlow(weight_type="atomic_number", padding=0.25),
        "limited": DensityFlow(weight_type="atomic_number"),
    }
    channels["limited"].MAX_ALLOWED_ATOMS = 2
    for name, feature in channels.items():
        feature.outkey = name
    return channels


def _pipeline(channels, outfile="", systems=("a", "b"), threads=1, writer=None):
    engine = Featurizer(
        writer=writer,
        parms=dict(
            dimensions=8,
            spacing=1.0,
            padding=1.0,
            cutoff=2.0,
            sigma=1.0,
            time_window=3,
            producer_threads=threads,
            device_context=False,
            **({"outfile": outfile} if outfile else {}),
        ),
    )
    for feature in channels.values():
        engine.register_feature(feature)
    engine.register_focus(FOCI.copy(), "absolute")
    engine.register_trajloader(
        TrajectoryLoader(
            [(s, s) for s in systems], trajtype=_Trajectory, trajids=list(systems)
        )
    )
    return engine


def _reference(name, system, frames, focus):
    """Scalar specification independent of Nearl's crop, cache and gather."""
    radius = 4.25 if name == "tight" else 5
    residues = RESIDS[system]
    rows = []
    for frame in frames:
        ids = [i for i, point in enumerate(frame) if all(abs(point - focus) < radius)]
        if name in ("selected", "expanded"):
            ids = [i for i in ids if i in (0, 2)]
        if name == "expanded":
            keep = {residues[i] for i in ids}
            ids = [i for i, r in enumerate(residues) if r in keep]
        rows.append(ids[:2] if name == "limited" else ids)
    width = max(map(len, rows))
    coords = np.full((len(frames), width, 3), 99999.0, np.float32)
    weights = np.zeros((len(frames), width), np.float32)
    for t, ids in enumerate(rows):
        for j, i in enumerate(ids):
            coords[t, j] = frames[t, i] - focus + 3.5
            z = ELEMENTS[system][i]
            if name in ("carbon", "oxygen"):
                weights[t, j] = z == (6 if name == "carbon" else 8)
            else:
                weights[t, j] = i if name == "index" else z
    return coords, weights.ravel()


def _samples(systems):
    for system in systems:
        for window in np.split(XYZ, 2):
            for focus in FOCI:
                yield system, window, focus


@pytest.fixture(autouse=True)
def _isolate_cache(monkeypatch):
    monkeypatch.setattr(Feature, "_topology_cache", {})


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("shared", ["0", "1", "auto"])
@pytest.mark.parametrize("reverse", [False, True])
def test_multichannel_queries(monkeypatch, reverse, threads, shared):
    monkeypatch.setenv("NEARL_SHARED_QUERY", shared)
    monkeypatch.setenv("NEARL_QUERY_THREADS", "4")
    channels = _channels()
    if reverse:
        channels = dict(reversed(channels.items()))
    received = defaultdict(list)

    def record(feature, coords, weights):
        received[feature.outkey].append((coords.copy(), weights.copy()))
        return np.zeros((8, 8, 8), np.float32)

    for cls in (DensityFlow, MarchingObservers):
        monkeypatch.setattr(cls, "run", record)
        monkeypatch.setattr(cls, "dump", lambda self, result: None)
    _pipeline(channels, threads=threads).run()
    assert received.keys() == channels.keys()
    samples = list(_samples(("a", "b")))
    if threads > 1:
        # Only the element channel defines the permutation. Reordering
        # channels separately would hide misaligned rows in the output.
        def signature(pair):
            return tuple(array.tobytes() for array in pair)

        lookup = {
            signature(_reference("element", *sample)): sample for sample in samples
        }
        assert len(lookup) == len(samples)
        samples = [lookup.pop(signature(pair)) for pair in received["element"]]
        assert not lookup
    for name, tasks in received.items():
        assert len(tasks) == len(samples)
        for row, (actual, sample) in enumerate(zip(tasks, samples)):
            for got, want in zip(actual, _reference(name, *sample)):
                np.testing.assert_array_equal(
                    got, want, strict=True, err_msg=f"{name} row {row}"
                )


def test_empty_query_preserves_pending_sample():
    feature = _channels()["expanded"]
    _pipeline({"expanded": feature})
    traj = _Trajectory("a", "a")
    feature.cache(traj)
    pending = feature.query(traj.top, traj.xyz[:3], FOCI[0])
    empty = feature.query(traj.top, traj.xyz[:3], np.full(3, 100.0))
    assert empty[0].shape == (3, 0, 3)
    assert empty[1].shape == (0,)
    feature.query(traj.top, traj.xyz[3:], FOCI[1])
    for got, want in zip(pending, _reference("expanded", "a", XYZ[:3], FOCI[0])):
        np.testing.assert_array_equal(got, want, strict=True)


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("shared", ["0", "1", "auto"])
def test_multichannel_grids_match_independent_inputs(
    tmp_path, monkeypatch, threads, shared
):
    monkeypatch.setenv("NEARL_SHARED_QUERY", shared)
    monkeypatch.setenv("NEARL_QUERY_THREADS", "4")
    pytest.importorskip("nearl.all_actions")
    outfile = tmp_path / "channels.h5"
    channels = _channels()
    _pipeline(channels, str(outfile), ("a",), threads).run()
    with h5py.File(outfile) as data:
        for name, feature in channels.items():
            expected = np.stack(
                [feature.run(*_reference(name, *sample)) for sample in _samples(("a",))]
            )
            assert np.isfinite(expected).all() and np.any(expected)
            np.testing.assert_allclose(
                data[name][:], expected, atol=2e-6, rtol=1e-5, err_msg=name
            )


@pytest.mark.parametrize("workers", [1, 2, 4, 8])
@pytest.mark.parametrize("byres", [True, False])
def test_shared_window(byres, workers, monkeypatch):
    monkeypatch.setenv("NEARL_QUERY_THREADS", str(workers))
    from nearl._shared import query_window

    traj = _Trajectory("b", "b")
    channels = _channels()
    _pipeline(channels)
    group = list(channels.values())[:3]
    for feature in group:
        feature.selection = [0, 2]
        feature.byres = byres
        feature.MAX_ALLOWED_ATOMS = 2
        feature.dims = np.array([8, 10, 12])
        feature.cache(traj)
    group[0].cached_array *= -1
    frames = traj.xyz.astype(np.float64)
    centers = np.vstack([np.tile(FOCI, (8, 1)), [100, 100, 100]])
    result = list(query_window(group, traj.top, frames, centers))
    assert len(result) == 17
    for focus, row in zip(centers, result):
        assert row[0][0] is row[1][0]
        for feature, pair in zip(group, row):
            for actual, expected in zip(pair, feature.query(traj.top, frames, focus)):
                np.testing.assert_array_equal(actual, expected, strict=True)


def test_native_rejects_bad_columns():
    from nearl import host_actions

    with pytest.raises(ValueError):
        host_actions.query_observers(
            XYZ,
            np.zeros((2, 3, 3)),
            np.ones(5, bool),
            np.arange(5),
            False,
            np.ones((3, 4)),
            2,
            99999.0,
        )


def test_custom_query_preserves_order_and_exception(monkeypatch):
    from nearl._shared import window_rows

    monkeypatch.setenv("NEARL_SHARED_QUERY", "1")
    traj = _Trajectory("a", "a")
    channels = _channels()
    _pipeline(channels)
    group = list(channels.values())[:3]
    for feature in group:
        feature.cache(traj)

    def fail(*args):
        raise RuntimeError("custom query")

    group[-1].query = fail
    row = iter(next(window_rows(group, traj.top, traj.xyz, FOCI)))
    first = next(row)
    second = next(row)
    assert first[0] is not second[0]
    with pytest.raises(RuntimeError, match="custom query"):
        next(row)


def test_patched_query_is_not_bypassed(monkeypatch):
    from nearl._shared import query_window

    traj = _Trajectory("a", "a")
    channels = _channels()
    _pipeline(channels)
    group = list(channels.values())[:2]
    for feature in group:
        feature.cache(traj)
    monkeypatch.setattr(DensityFlow, "query", lambda self, *args: self.outkey)
    assert [list(row) for row in query_window(group, traj.top, traj.xyz, FOCI)] == [
        ["element", "carbon"]
    ] * len(FOCI)


def test_query_override_before_shared_import():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import os
import numpy as np
from nearl.features import DensityFlow
assert "nearl._shared" not in sys.modules
def fail(*args):
    raise RuntimeError("patched early")
DensityFlow.query = fail
from nearl._shared import window_rows
from types import SimpleNamespace
os.environ["NEARL_SHARED_QUERY"]="1"
t = SimpleNamespace(top=SimpleNamespace(n_atoms=1,atoms=[SimpleNamespace(atomic_number=6,resid=0)]))
group = [DensityFlow(weight_type="mass",padding=1.,spacing=1.,dims=8) for _ in range(2)]
for f in group:
    f.cache(t)
    f.spacing = 1.
try:
    list(next(window_rows(group,t.top,np.zeros((1,1,3)),np.zeros((1,3)))))
except RuntimeError as err:
    assert str(err) == "patched early"
else:
    raise AssertionError("query override bypassed")
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("on_class", [False, True])
def test_mutating_run_cannot_corrupt_sibling(monkeypatch, threads, on_class):
    monkeypatch.setenv("NEARL_SHARED_QUERY", "1")
    channels = {k: v for k, v in _channels().items() if k in ("element", "carbon")}
    seen = []

    def record(self, coords, weights):
        if self.outkey == "element":
            coords.fill(-777)
        else:
            seen.append(coords.copy())
        return np.zeros((8, 8, 8), np.float32)

    if on_class:
        monkeypatch.setattr(DensityFlow, "run", record)
    else:
        for feature in channels.values():
            monkeypatch.setattr(feature, "run", record.__get__(feature))
    monkeypatch.setattr(DensityFlow, "dump", lambda *args: None)
    _pipeline(channels, threads=threads).run()
    assert len(seen) == 8
    assert all(not np.any(coords == -777) for coords in seen)


@pytest.mark.parametrize("workers", ["0", "9", "-1", "bad"])
def test_worker_limit(monkeypatch, workers):
    from nearl._shared import query_window

    monkeypatch.setenv("NEARL_QUERY_THREADS", workers)
    traj = _Trajectory("a", "a")
    channels = _channels()
    _pipeline(channels)
    group = list(channels.values())[:2]
    for f in group:
        f.cache(traj)
    with pytest.raises(ValueError, match="NEARL_QUERY_THREADS"):
        list(query_window(group, traj.top, traj.xyz, FOCI))


def test_native_worker_batches_reuse_and_errors():
    from nearl import host_actions as host

    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(11, 113, 3))
    xyz[0] = 100.0
    boxes = np.array(
        [[[-1, -1, -1], [1, 1, 1], [i, -i, 0]] for i in range(5)], np.float32
    )
    selected = np.arange(113) % 3 != 0
    resids = np.arange(113) // 3 - 7
    columns = rng.normal(size=(4, 113)).astype(np.float32)

    def query(pool, cols=columns):
        return host.query_observers(
            xyz, boxes, selected, resids, True, cols, 19, 99999.0, pool
        )

    for count in (0, 9):
        with pytest.raises(ValueError):
            host._QueryWorkers(count)
    pool = host._QueryWorkers(4)
    with pytest.raises(ValueError):
        query(pool, columns[:, :-1])
    pending = query(pool)
    query(pool, columns * 2)
    for i, (coords, weights, counts) in enumerate(pending):
        for f, frame in enumerate(xyz):
            seeds = selected & (np.abs(frame) < 1).all(axis=1)
            ids = np.flatnonzero(np.isin(resids, resids[seeds]))
            assert counts[f] == len(ids)
            ids = ids[:19]
            k = len(ids)
            np.testing.assert_array_equal(
                coords[f, :k], frame[ids].astype(np.float32) + boxes[i, 2]
            )
            np.testing.assert_array_equal(weights[:, f, :k], columns[:, ids])
            assert (coords[f, k:] == 99999).all() and (weights[:, f, k:] == 0).all()


def test_worker_budget_and_shutdown(monkeypatch):
    from nearl import host_actions
    from nearl._shared import query_threads

    monkeypatch.setenv("NEARL_QUERY_THREADS", "8")
    monkeypatch.setenv("NEARL_SHARED_QUERY", "1")
    monkeypatch.setattr(
        "os.sched_getaffinity", lambda pid: set(range(4)), raising=False
    )
    assert query_threads(2) == 2
    assert query_threads(8) == 1
    pools = []
    original = host_actions._QueryWorkers

    def track(n):
        pools.append(original(n))
        return pools[-1]

    monkeypatch.setattr(host_actions, "_QueryWorkers", track)

    def run(self, coords, weights):
        return np.zeros((8, 8, 8), np.float32)

    monkeypatch.setattr(DensityFlow, "run", run)
    monkeypatch.setattr(DensityFlow, "dump", lambda *a: None)
    group = {k: v for k, v in _channels().items() if k in ("element", "carbon")}
    _pipeline(group, threads=2).run()
    assert len(pools) == 2
    assert all(pool.closed for pool in pools)


def test_failed_window_closes_helpers(monkeypatch):
    from nearl import host_actions
    from nearl._shared import query_window

    monkeypatch.setenv("NEARL_QUERY_THREADS", "2")
    monkeypatch.setattr("os.sched_getaffinity", lambda pid: {0, 1}, raising=False)
    traj = _Trajectory("a", "a")
    channels = _channels()
    _pipeline(channels)
    group = list(channels.values())[:2]
    for f in group:
        f.cache(traj)
    pool = host_actions._QueryWorkers(2)
    monkeypatch.setattr(host_actions, "_QueryWorkers", lambda n: pool)

    def fail(*args):
        raise RuntimeError("batch failed")

    monkeypatch.setattr(group[0], "_warn_counts", fail)
    with pytest.raises(RuntimeError, match="batch failed") as raised:
        list(query_window(group, traj.top, traj.xyz, FOCI))
    assert raised.traceback and pool.closed


def test_worker_exceptions_and_reuse(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path

    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("native worker test requires g++")
    here = Path(__file__).parent
    binary = tmp_path / "query_workers"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-pthread",
            "-I",
            here.parent / "src",
            here / "query_workers.cpp",
            "-o",
            binary,
        ],
        check=True,
    )
    subprocess.run([binary], check=True, timeout=30)


@pytest.mark.parametrize("suffix", ["1", "coordinator"])
def test_partial_producer_startup_joins_started_threads(monkeypatch, suffix):
    import threading

    monkeypatch.setenv("NEARL_SHARED_QUERY", "1")
    monkeypatch.setenv("NEARL_QUERY_THREADS", "2")
    started = []
    start = threading.Thread.start

    def limited_start(thread):
        if thread.name == f"nearl-cpu-producer-{suffix}":
            raise RuntimeError("thread limit reached")
        start(thread)
        if thread.name.startswith("nearl-"):
            started.append(thread)

    monkeypatch.setattr(threading.Thread, "start", limited_start)
    engine = _pipeline(_channels(), threads=2)
    with pytest.raises(RuntimeError, match="thread limit reached"):
        engine.run()
    assert started and not any(thread.is_alive() for thread in started)


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("setting", [None, "auto", "1", "0"])
def test_density_batch_dispatch_and_fallback(monkeypatch, tmp_path, threads, setting):
    cuda = pytest.importorskip("nearl.all_actions")
    for key in ("NEARL_SHARED_QUERY", "NEARL_BATCH_DENSITY"):
        if setting is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, setting)
    calls = []
    native = cuda._density_channels

    def track(coords, weights, *args):
        calls.append(len(weights))
        return native(coords, weights, *args)

    monkeypatch.setattr(cuda, "_density_channels", track)
    for mixed in (False, True):
        group = dict(list(_channels().items())[:3])
        group["second"] = DensityFlow(weight_type="atomic_number", outkey="second")
        if mixed:
            group["carbon"].sigma = 1.5
        output = tmp_path / f"{mixed}.h5"
        _pipeline(group, str(output), ("a",), threads).run()
        with h5py.File(output) as data:
            for name, f in group.items():
                expected = [
                    f.run(*_reference("element" if name == "second" else name, *sample))
                    for sample in _samples(("a",))
                ]
                np.testing.assert_allclose(
                    data[name][:], expected, atol=2e-6, rtol=1e-5
                )
        assert calls == (
            [] if mixed or setting == "0" else [4] * len(list(_samples(("a",))))
        )
        calls.clear()


def test_density_fallback_respects_native_hook_and_single_task_capacity(monkeypatch):
    from types import SimpleNamespace

    from nearl import commands
    from nearl.pipeline import PrefetchBuffer

    monkeypatch.setenv("NEARL_SHARED_QUERY", "1")
    monkeypatch.setenv("NEARL_BATCH_DENSITY", "1")
    calls = []

    def spy(*args):
        calls.append(True)
        return np.zeros((8, 8, 8), np.float32)

    monkeypatch.setattr(commands, "all_actions", SimpleNamespace(density_flow=spy))
    monkeypatch.setattr(DensityFlow, "dump", lambda *args: None)
    group = dict(list(_channels().items())[:3])
    group["second"] = DensityFlow(weight_type="atomic_number")
    _pipeline(group, systems=("a",)).run()
    assert len(calls) == 4 * len(list(_samples(("a",))))
    queued = []
    put = PrefetchBuffer.put

    def track(self, item):
        queued.append(item)
        return put(self, item)

    monkeypatch.setattr(PrefetchBuffer, "put", track)
    _pipeline(_channels(), systems=("a",))._produce_tasks(PrefetchBuffer(capacity=100))
    assert len(queued) == len(_channels()) * len(list(_samples(("a",))))
    assert all(type(item) is tuple and isinstance(item[0], Feature) for item in queued)


def test_density_hook_before_commands_import():
    """Simulate an application instrumenting the CUDA binding during startup."""
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import types
import numpy as np
import nearl

try:
    from nearl import all_actions as cuda
except ImportError:
    cuda = types.ModuleType('nearl.all_actions')
    nearl.all_actions = cuda
    cuda._native_density_flow = cuda.density_flow = lambda *a: None
    cuda._density_channels = lambda *a: None

assert 'nearl.commands' not in sys.modules
original = cuda.density_flow
cuda.density_flow = lambda *a: None
from nearl._shared import can_batch_density
from nearl.features import DensityFlow
coords = np.ones((1, 1, 3), dtype=np.float32)
bundle = [(DensityFlow(dims=8, spacing=1., sigma=1., cutoff=2.),
           (coords, np.ones(1, dtype=np.float32))) for _ in range(4)]
assert not can_batch_density(bundle)
cuda.density_flow = original
assert can_batch_density(bundle)
del cuda._native_density_flow
assert not can_batch_density(bundle)
""",
        ],
        check=True,
    )


def test_density_fallback_for_slotted_backend(monkeypatch):
    from nearl import commands
    from nearl._shared import can_batch_density

    class Backend:
        __slots__ = ()

        def density_flow(self, *args):
            return np.zeros((8, 8, 8), dtype=np.float32)

    monkeypatch.setattr(commands, "all_actions", Backend())
    coords = np.ones((1, 1, 3), dtype=np.float32)
    assert not can_batch_density([(DensityFlow(), (coords, np.ones(1)))] * 4)


@pytest.mark.parametrize("threads", [1, 2])
def test_mixed_execution_in_registration_order(monkeypatch, tmp_path, threads):
    from nearl.plugins import FeatureSpec

    cuda = pytest.importorskip("nearl.all_actions")
    monkeypatch.setenv("NEARL_SHARED_QUERY", "1")
    monkeypatch.setenv("NEARL_BATCH_DENSITY", "1")
    calls = []
    native = cuda._density_channels
    observer = MarchingObservers.run

    def track(coords, weights, *args):
        calls.append(len(weights))
        return native(coords, weights, *args)

    def observe(self, *args):
        calls.append("observer")
        return observer(self, *args)

    monkeypatch.setattr(cuda, "_density_channels", track)
    monkeypatch.setattr(MarchingObservers, "run", observe)
    channels = {}
    for prefix in ("a", "b"):
        for i in range(4):
            key = prefix + str(i)
            channels[key] = FeatureSpec(
                "DensityFlow", weight_type="atomic_number", outkey=key
            )
        if prefix == "a":
            channels["observer"] = _channels()["observer"]
    path = tmp_path / "mixed.h5"
    engine = _pipeline(channels, str(path), ("a",), threads)
    engine.run()
    samples = list(_samples(("a",)))
    assert calls == [4, "observer", 4] * len(samples)
    with h5py.File(path) as output:
        for feature in engine.FEATURESPACE:
            expected = [
                feature.run(*_reference("element", *sample)) for sample in samples
            ]
            np.testing.assert_allclose(
                output[feature.outkey][:], expected, atol=2e-6, rtol=1e-5
            )


@pytest.mark.parametrize("threads", [1, 2])
def test_registered_plugin_keeps_query_and_run_hooks(threads, monkeypatch):
    from nearl.plugins import FeatureRegistry

    registry = FeatureRegistry()
    monkeypatch.setenv("NEARL_SHARED_QUERY", "1")
    monkeypatch.setenv("NEARL_BATCH_DENSITY", "1")
    received = []

    @registry.register("custom")
    class Descriptor(DensityFlow):
        def query(self, top, frames, focus):
            return (self.outkey, top.atoms[0].atomic_number, tuple(focus))

        def run(self, *payload):
            received.append(payload)
            return np.zeros((8, 8, 8), dtype=np.float32)

        def dump(self, result):
            pass

    channels = {str(i): registry.create("custom", outkey=str(i)) for i in range(4)}
    _pipeline(channels, threads=threads).run()
    expected = [
        (ELEMENTS[key][0], tuple(focus)) for key, _, focus in _samples(("a", "b"))
    ]
    assert [name for name, *_ in received] == list(channels) * len(expected)
    assert sorted((z, focus) for _, z, focus in received) == sorted(expected * 4)


def test_planned_batch_rechecks_hooks_before_it_runs(monkeypatch):
    from types import ModuleType

    from nearl import commands
    from nearl._execution import ExecutionPlan, execute

    backend = ModuleType("test_backend")
    backend.density_flow = backend._native_density_flow = lambda *args: None
    backend._density_channels = lambda *args: pytest.fail("stale batch used")
    monkeypatch.setattr(commands, "all_actions", backend)
    monkeypatch.setenv("NEARL_BATCH_DENSITY", "1")
    channels = [
        DensityFlow(dims=8, spacing=1, sigma=1, cutoff=2, outkey=str(i))
        for i in range(4)
    ]
    plan = ExecutionPlan(channels)
    coords = np.ones((1, 1, 3), dtype=np.float32)
    row = [(coords, np.array([i], dtype=np.float32)) for i in range(4)]
    (task,) = plan.tasks(row)
    monkeypatch.setattr(
        DensityFlow, "run", lambda self, points, weights: weights.item()
    )
    calls = []
    execute(task, lambda feature, result: calls.append((feature.outkey, result)))
    assert calls == [(str(i), i) for i in range(4)]


def test_density_plan_checks_grid_shape_and_memory_limit(monkeypatch):
    from types import ModuleType

    from nearl import commands
    from nearl._shared import can_batch_density

    backend = ModuleType("test_backend")
    backend.density_flow = backend._native_density_flow = lambda *args: None
    backend._density_channels = lambda *args: None
    monkeypatch.setattr(commands, "all_actions", backend)
    coords = np.ones((1, 1, 3), dtype=np.float32)
    group = [
        (DensityFlow(dims=[8, 9, 10], spacing=1, sigma=1, cutoff=2), (coords, None))
        for _ in range(4)
    ]
    assert can_batch_density(group)
    group[-1][0].dims[:] = [10, 9, 8]
    assert not can_batch_density(group)
    for channel, _ in group:
        channel.dims[:] = [2**22, 2**22, 2**22]
    assert not can_batch_density(group)


def test_mixed_plan_order_without_cuda(monkeypatch):
    from types import ModuleType

    from nearl import commands
    from nearl._execution import ExecutionPlan, execute

    backend = ModuleType("test_backend")
    backend.density_flow = backend._native_density_flow = lambda *args: pytest.fail(
        "missed batch"
    )
    calls = []

    def batched(coords, weights, *args):
        calls.append(tuple(weights[:, 0]))
        return weights[:, 0].copy()

    backend._density_channels = batched
    monkeypatch.setattr(commands, "all_actions", backend)
    monkeypatch.setenv("NEARL_BATCH_DENSITY", "1")
    channels = [DensityFlow(dims=1, spacing=1, sigma=1, cutoff=2) for _ in range(9)]
    channels[4] = _channels()["observer"]

    def observe(coords, weights):
        calls.append("observer")
        return weights

    monkeypatch.setattr(channels[4], "run", observe)
    coords = np.ones((1, 1, 3), dtype=np.float32)
    row = [(coords, np.array([i], dtype=np.float32)) for i in range(9)]
    results = []
    execute(
        list(ExecutionPlan(channels).tasks(row)),
        lambda f, result: results.append((f, result.item())),
    )
    assert calls == [(0, 1, 2, 3), "observer", (5, 6, 7, 8)]
    assert results == list(zip(channels, range(9)))


@pytest.mark.parametrize("threads", [1, 2])
def test_device_batches(monkeypatch, threads):
    from nearl import commands
    from nearl.io import DLPackWriter, MemoryWriter

    pytest.importorskip("nearl.all_actions")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    def engine(writer):
        group = _channels()
        from nearl.features import AtomicNumber

        group["static"] = AtomicNumber(outkey="static")
        group["tight"].run = lambda *args: np.array([4, 7], dtype=np.int32)[::-1]
        group["limited"].run = lambda *args: 16777217.0
        return _pipeline(
            group, systems=("a", "b")[:threads], threads=threads, writer=writer
        )

    host = MemoryWriter(batch_size=3)
    engine(host).run()
    pointers = []
    original = commands.density_flow_dlpack

    def track(*args, **kwargs):
        grid = original(*args, **kwargs)
        pointers.append(grid.data_ptr())
        return grid

    monkeypatch.setattr(commands, "density_flow_dlpack", track)
    writer = DLPackWriter(batch_size=3)
    stream = engine(writer)
    batches = list(stream.iter_batches())
    assert [len(b.sample_ids) for b in batches] == (
        [3, 1] if threads == 1 else [3, 3, 2]
    )
    assert not writer.batches

    def locations(b):
        return zip(b.trajectory_ids, b.frame_indices, b.observer_indices)

    refs = {
        loc: (ref, i) for ref in host.batches for i, loc in enumerate(locations(ref))
    }
    for batch in batches:
        assert batch["limited"].dtype == torch.float64
        for key in batch.arrays:
            expected = np.stack(
                [ref[key][i] for ref, i in (refs[loc] for loc in locations(batch))]
            )
            value = batch[key]
            assert value.is_cuda and value.is_contiguous()
            assert torch.from_dlpack(value).data_ptr() == value.data_ptr()
            np.testing.assert_allclose(
                value.cpu().numpy(), expected, rtol=1e-6, atol=1e-6
            )
        assert all(row.data_ptr() in pointers for row in batch["element"])
    stream.run()
    np.testing.assert_array_equal(writer["tight"].cpu().numpy(), host["tight"])


@pytest.mark.parametrize("cutoff", [2.0, 6.0])
def test_density_channels_device_stride(cutoff):
    cuda = pytest.importorskip("nearl.all_actions")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dims = np.array([4, 5, 6], dtype=np.int32)
    coords = np.array([[[1, 2, 3]], [[2, 2, 2]]], dtype=np.float32)
    weights = np.arange(8, dtype=np.float32).reshape(4, 2)
    args = (coords, weights, dims, 1.0, cutoff, 1.0, 1)
    target = torch.full((4, 3, *dims), -99.0, device="cuda")
    for row in (-1, 3):
        with pytest.raises(ValueError):
            cuda._density_channels_into(*args, target, 3, row)
    with pytest.raises(ValueError):
        cuda._density_channels_into(*args, target, 2, 0)
    cuda._density_channels_into(*args, target, 3, 1)
    np.testing.assert_array_equal(target[:, [0, 2]].cpu().numpy(), -99.0)
    expected = np.stack(
        [cuda.density_flow(coords, column, *args[2:]).ravel() for column in weights]
    )
    np.testing.assert_allclose(
        target[:, 1].reshape(4, -1).cpu().numpy(), expected, rtol=1e-6, atol=1e-6
    )


def test_device_group_lifetime_and_hooks(monkeypatch):
    import weakref

    from nearl import commands
    from nearl.io import DLPackWriter, MemoryWriter

    cuda = pytest.importorskip("nearl.all_actions")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setenv("NEARL_SHARED_QUERY", "1")
    monkeypatch.setenv("NEARL_BATCH_DENSITY", "1")

    def engine(writer):
        group = {
            str(i): DensityFlow(weight_type="atomic_number", outkey=str(i))
            for i in range(4)
        }
        return _pipeline(group, systems=("a",), writer=writer)

    host = MemoryWriter(batch_size=2)
    engine(host).run()
    writer = DLPackWriter(batch_size=2)
    stream = engine(writer)
    calls = []
    original = cuda._density_channels_into

    def track(*args):
        if len(calls) == 2:
            assert previous() is None
        calls.append(args[-1])
        original(*args)

    monkeypatch.setattr(cuda, "_density_channels_into", track)
    iterator = stream.iter_batches()
    first = next(iterator)
    previous = weakref.ref(first)
    del first
    second = next(iterator)
    iterator.close()
    assert calls == [0, 1, 0, 1]
    for key in second.arrays:
        np.testing.assert_allclose(
            second[key].cpu().numpy(), host[key][2:], rtol=1e-6, atol=1e-6
        )

    def custom(*args):
        return np.full((8, 8, 8), 17.0, dtype=np.float32)

    monkeypatch.setattr(commands, "density_flow", custom)
    stream.run()
    np.testing.assert_array_equal(writer["0"].cpu().numpy(), 17.0)

    scale = torch.ones((), device="cuda", requires_grad=True)
    loss = (scale * second["0"]).sum()
    second["1"].div_(2)
    loss.backward()
    torch.testing.assert_close(scale.grad, second["0"].sum())

    monkeypatch.setattr(commands, "density_flow", commands._DENSITY_FLOW)

    def intercepted(*args, **kwargs):
        raise RuntimeError("DLPack command intercepted")

    monkeypatch.setattr(commands, "density_flow_dlpack", intercepted)
    with pytest.raises(RuntimeError, match="DLPack command intercepted"):
        stream.run()


@pytest.mark.parametrize("setting", [None, "auto", "1", "0"])
def test_shared_defaults(monkeypatch, setting):
    from nearl._execution import ExecutionPlan
    from nearl._shared import window_rows

    if setting is None:
        monkeypatch.delenv("NEARL_SHARED_QUERY", raising=False)
    else:
        monkeypatch.setenv("NEARL_SHARED_QUERY", setting)
    monkeypatch.setenv("NEARL_BATCH_DENSITY", "0")
    traj = _Trajectory("a", "a")
    channels = _channels()
    _pipeline(channels)
    group = list(channels.values())[:2]
    for f in group:
        f.cache(traj)
    assert not ExecutionPlan(group * 2).ranges
    for row in window_rows(group, traj.top, traj.xyz, FOCI):
        first, second = row
        assert (first[0] is second[0]) == (setting != "0")


@pytest.mark.parametrize("setting", [None, "auto"])
def test_automatic_query_budget(monkeypatch, setting):
    from nearl._shared import query_threads

    if setting is None:
        monkeypatch.delenv("NEARL_QUERY_THREADS", raising=False)
    else:
        monkeypatch.setenv("NEARL_QUERY_THREADS", setting)
    monkeypatch.setattr(
        "os.sched_getaffinity", lambda pid: set(range(8)), raising=False
    )
    assert query_threads() == 4
    assert query_threads(4) == 2
    assert query_threads(10) == 1


def test_legacy_host_without_batch_support(monkeypatch):
    from types import ModuleType

    from nearl import commands
    from nearl._shared import window_rows

    traj = _Trajectory("a", "a")
    channels = _channels()
    _pipeline(channels)
    group = list(channels.values())[:2]
    for f in group:
        f.cache(traj)
    legacy = ModuleType("host_actions")
    for name in vars(commands.host_actions):
        if name not in ("_QueryWorkers", "query_observers"):
            setattr(legacy, name, getattr(commands.host_actions, name))
    monkeypatch.setattr(commands, "host_actions", legacy)
    monkeypatch.delenv("NEARL_SHARED_QUERY", raising=False)
    for row in window_rows(group, traj.top, traj.xyz, FOCI):
        first, second = row
        assert first[0] is not second[0]


@pytest.mark.parametrize("hook", ["crop", "crop_mask", "batched_gather"])
def test_query_helpers_keep_custom_behavior(monkeypatch, hook):
    from nearl import commands
    from nearl._shared import window_rows
    from nearl.features import base

    traj = _Trajectory("a", "a")
    channels = _channels()
    _pipeline(channels)
    group = list(channels.values())[:2]
    for f in group:
        f.cache(traj)

    def stop(*args, **kwargs):
        raise RuntimeError("custom helper")

    monkeypatch.setattr(base if hook == "crop" else commands.host_actions, hook, stop)
    with pytest.raises(RuntimeError, match="custom helper"):
        list(next(window_rows(group, traj.top, traj.xyz, FOCI)))


@pytest.mark.parametrize("hook", ["density_flow", "marching_observer", "_measure"])
def test_command_hooks_cannot_mutate_siblings(monkeypatch, hook):
    from nearl import commands

    seen = []

    def edit(coords, *args):
        seen.append(coords.copy())
        coords.fill(-777)
        return np.zeros((8, 8, 8), np.float32)

    if hook == "_measure":
        monkeypatch.setattr(Feature, hook, lambda self, fn, *args: edit(*args))
    else:
        monkeypatch.setattr(commands, hook, edit)
    cls = MarchingObservers if hook == "marching_observer" else DensityFlow
    monkeypatch.setattr(cls, "dump", lambda *args: None)
    group = {k: cls(weight_type="atomic_number", outkey=k) for k in ("a", "b")}
    _pipeline(group, systems=("a",)).run()
    assert seen and not any(np.any(x == -777) for x in seen)


def test_single_channel_ignores_unused_worker_setting(monkeypatch):
    monkeypatch.setenv("NEARL_QUERY_THREADS", "16")
    monkeypatch.setattr(DensityFlow, "run", lambda *args: np.zeros((8, 8, 8)))
    monkeypatch.setattr(DensityFlow, "dump", lambda *args: None)
    _pipeline({"element": _channels()["element"]}, systems=("a",)).run()


@pytest.mark.parametrize("threads", [1, 2])
def test_opted_in_shared_plugin(monkeypatch, threads):
    from nearl.backends import FeatureCapabilities

    @FeatureCapabilities(shared_query=True)
    class Descriptor(DensityFlow):
        def run(self, coords, weights):
            received.append((coords.copy(), weights.copy()))
            coords.fill(-1)
            return np.zeros((8, 8, 8), np.float32)

        def dump(self, result):
            pass

    monkeypatch.setenv("NEARL_SHARED_QUERY", "1")
    channels = {
        str(i): Descriptor(
            weight_type="atomic_number", outkey=str(i), selection=[0, 2], byres=True
        )
        for i in range(2)
    }
    received = []
    from nearl import commands

    original = commands.host_actions.query_observers
    observed = []

    def spy(*args):
        observed.append(args[5].shape[0])
        return original(*args)

    monkeypatch.setattr(commands.host_actions, "query_observers", spy)
    _pipeline(channels, threads=threads).run()
    assert observed and set(observed) == {2}
    expected = [_reference("expanded", *sample) for sample in _samples(("a", "b"))]

    def signature(pair):
        return tuple(a.tobytes() for a in pair)

    for offset in range(2):
        assert sorted(map(signature, received[offset::2])) == sorted(
            map(signature, expected)
        )

    def fail(*args):
        raise RuntimeError("plugin query override")

    monkeypatch.setattr(Descriptor, "query", fail)
    with pytest.raises(RuntimeError, match="plugin query override"):
        _pipeline(channels, threads=threads).run()


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("focused", [False, True])
def test_plugin_operator_pipeline(monkeypatch, threads, focused):
    from nearl.backends import FeatureCapabilities, backends
    from nearl.io import MemoryWriter

    monkeypatch.setattr(backends, "_operators", {})

    @FeatureCapabilities("cpu", "test.weights")
    class Descriptor(Feature):
        def query(self, top, frames, focus):
            return (int(self.outkey), top.atoms[0].atomic_number)

        def run(self, *args):
            pytest.fail("operator should handle this sample")

    @backends.register("cpu", "test.weights", min_channels=2, max_channels=2)
    def compute(batch):
        return [z + i for _, (i, z) in batch]

    writer = MemoryWriter(batch_size=3)
    channels = {str(i): Descriptor(outkey=str(i)) for i in range(2)}
    engine = _pipeline(channels, threads=threads, writer=writer)
    if not focused:
        engine.FOCALPOINTS_PROTOTYPE = None
    engine.run()
    copies = 4 if focused else 2
    assert sorted(writer["0"]) == [6] * copies + [8] * copies
    np.testing.assert_array_equal(writer["0"] + 1, writer["1"])


def test_shared_plugin_respects_cooperative_query(monkeypatch):
    from nearl._shared import query_window
    from nearl.backends import FeatureCapabilities
    from nearl.features import DynamicFeature

    class Mixin(DynamicFeature):
        pass

    @FeatureCapabilities(shared_query=True)
    class Descriptor(DensityFlow, Mixin):
        pass

    def custom(self, *args):
        raise RuntimeError("cooperative query")

    monkeypatch.setattr(Mixin, "query", custom, raising=False)
    with pytest.raises(TypeError, match="dynamic query"):
        FeatureCapabilities(shared_query=True)(type("Other", (DensityFlow, Mixin), {}))

    traj = _Trajectory("a", "a")
    channels = [
        Descriptor(weight_type="atomic_number", outkey=str(i)) for i in range(2)
    ]
    _pipeline(dict(enumerate(channels)))
    for feature in channels:
        feature.cache(traj)
    with pytest.raises(RuntimeError, match="cooperative query"):
        list(next(query_window(channels, traj.top, traj.xyz, FOCI)))


def test_plugin_import_under_query_instrumentation(monkeypatch):
    from nearl._shared import query_window
    from nearl.backends import FeatureCapabilities

    def patched(*args):
        raise RuntimeError("instrumented")

    monkeypatch.setattr(DensityFlow, "query", patched)

    @FeatureCapabilities(shared_query=True)
    class Descriptor(DensityFlow):
        pass

    traj = _Trajectory("a", "a")
    with pytest.raises(RuntimeError, match="instrumented"):
        list(next(query_window([Descriptor(), Descriptor()], traj.top, traj.xyz, FOCI)))


@pytest.mark.parametrize("reverse", [True, False])
def test_shared_plugin_ignores_initial_mask_without_selection(reverse):
    from nearl._shared import query_window
    from nearl.backends import FeatureCapabilities

    @FeatureCapabilities(shared_query=True)
    class Descriptor(DensityFlow):
        def cache(self, traj):
            super().cache(traj)
            self.selected = self.atomic_numbers > 6

    traj = _Trajectory("a", "a")
    channels = [
        Descriptor(weight_type="atomic_number", outkey="plugin"),
        _channels()["element"],
    ]
    if reverse:
        channels.reverse()
    _pipeline(dict(enumerate(channels)))
    for f in channels:
        f.cache(traj)
    row = next(query_window(channels, traj.top, traj.xyz[:3], FOCI))
    expected = _reference("element", "a", traj.xyz[:3], FOCI[0])
    for coords, weights in row:
        np.testing.assert_array_equal(coords, expected[0])
        np.testing.assert_array_equal(weights, expected[1])


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("focused", [False, True])
def test_operator_checks_producer_query(monkeypatch, threads, focused):
    from nearl.backends import FeatureCapabilities, backends
    from nearl.io import MemoryWriter

    monkeypatch.setattr(backends, "_operators", {})

    @FeatureCapabilities("cpu", "test.clone")
    class Descriptor(Feature):
        def cache(self, traj):
            if self.outkey == "modified":
                self.query = lambda *args: (np.array([1, 2]),)

        def query(self, *args):
            return (np.array([1]),)

        def run(self, values):
            return values.sum()

    @backends.register("cpu", "test.clone", max_channels=2)
    def compute(batch):
        # The original query guarantees exactly one element.
        return [v[0] for _, (v,) in batch]

    writer = MemoryWriter(batch_size=3)
    channels = {k: Descriptor(outkey=k) for k in ("plain", "modified")}
    engine = _pipeline(channels, threads=threads, writer=writer)
    if not focused:
        engine.FOCALPOINTS_PROTOTYPE = None
    engine.run()
    np.testing.assert_array_equal(writer["modified"], 3)
    np.testing.assert_array_equal(writer["plain"], 1)


@pytest.mark.parametrize(
    "labels", [["1", "01", "2", "02", "3"], ["A:1", "B:1", "C", "D", "E"]]
)
def test_shared_plugin_preserves_residue_identifiers(labels):
    from nearl._shared import query_window
    from nearl.backends import FeatureCapabilities

    @FeatureCapabilities(shared_query=True)
    class Descriptor(DensityFlow):
        def cache(self, traj):
            super().cache(traj)
            self.resids = np.array(labels)

    traj = _Trajectory("a", "a")
    channels = [
        Descriptor(weight_type="atomic_number", byres=True, outkey=str(i))
        for i in range(2)
    ]
    _pipeline(dict(enumerate(channels)))
    for f in channels:
        f.cache(traj)
    row = next(query_window(channels, traj.top, traj.xyz[:1], FOCI))
    for coords, weights in row:
        np.testing.assert_array_equal(weights, [6, 7, 16])
        assert coords.shape == (1, 3, 3)
