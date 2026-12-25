"""Unit tests for the DLPack interop of the ``*_dlpack`` commands.

Each command has two destinations and both are covered here:

  out=None   allocate a ``DeviceArray`` and hand it back; the caller adopts it
             with ``torch.from_dlpack`` (or cupy, or jax -- nothing here is
             torch-specific, which ``test_importing_commands_does_not_pull_in_torch``
             pins down).
  out=<obj>  write into a caller-owned CUDA buffer, reached through that
             object's ``__dlpack__``.

The rejection tests matter as much as the equality ones. This path used to take
a bare integer pointer, so a CPU tensor, a float64 tensor, a strided view or a
grid shape that disagreed with ``grid_dims`` all produced an out-of-bounds
device write instead of an exception.

    python -m pytest pytests/test_dlpack_paths.py -v
"""

import gc
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

try:
    import torch
except ImportError as exc:  # absent, or installed but unusable
    pytest.skip(f"torch is unavailable: {exc}", allow_module_level=True)

from nearl import commands

if not torch.cuda.is_available():
    pytest.skip("no CUDA device visible", allow_module_level=True)

ATOM_NR = 100
FRAME_NR = 20
DIMS = (16, 16, 16)
SPACING, CUTOFF, SIGMA = 0.5, 2.5, 1.0
NUMEL = DIMS[0] * DIMS[1] * DIMS[2]

_rng = np.random.default_rng(0)
COORDS = _rng.normal(size=(ATOM_NR, 3), loc=5, scale=2).astype(np.float32)
WEIGHTS_FRAME = np.full((ATOM_NR,), 16.0, dtype=np.float32)
TRAJ = _rng.normal(size=(FRAME_NR, ATOM_NR, 3), loc=5, scale=2).astype(np.float32)
WEIGHTS_TRAJ = np.full((FRAME_NR * ATOM_NR,), 16.0, dtype=np.float32)


# (id, numpy-returning reference, dlpack command taking **kwargs)
CASES = [
    (
        "voxelize",
        lambda: commands.frame_voxelize(
            COORDS, WEIGHTS_FRAME, DIMS, SPACING, CUTOFF, SIGMA
        ),
        lambda **kw: commands.frame_voxelize_dlpack(
            COORDS, WEIGHTS_FRAME, DIMS, SPACING, CUTOFF, SIGMA, **kw
        ),
    ),
    (
        "observation",
        lambda: commands.frame_observation(
            COORDS, WEIGHTS_FRAME, DIMS, SPACING, CUTOFF, 1
        ),
        lambda **kw: commands.frame_observation_dlpack(
            COORDS, WEIGHTS_FRAME, DIMS, SPACING, CUTOFF, 1, **kw
        ),
    ),
    (
        "observer",
        lambda: commands.marching_observer(
            TRAJ, WEIGHTS_TRAJ, DIMS, SPACING, CUTOFF, 1, 1
        ),
        lambda **kw: commands.marching_observer_dlpack(
            TRAJ, WEIGHTS_TRAJ, DIMS, SPACING, CUTOFF, 1, 1, **kw
        ),
    ),
    (
        "flow",
        lambda: commands.density_flow(
            TRAJ, WEIGHTS_TRAJ, DIMS, SPACING, CUTOFF, SIGMA, 1
        ),
        lambda **kw: commands.density_flow_dlpack(
            TRAJ, WEIGHTS_TRAJ, DIMS, SPACING, CUTOFF, SIGMA, 1, **kw
        ),
    ),
]
IDS = [case[0] for case in CASES]


@pytest.fixture()
def device_context():
    commands.init_context()
    assert commands.context_valid()
    yield
    if commands.context_valid():
        commands.finalize_context()


@pytest.fixture(params=CASES, ids=IDS)
def case(request):
    """(reference, dlpack) callables for one command."""
    _, reference, dlpack = request.param
    return reference, dlpack


def assert_matches(reference, actual):
    values = actual.cpu().numpy() if hasattr(actual, "cpu") else np.asarray(actual)
    assert np.isfinite(values).all()
    assert np.allclose(reference, values, rtol=1e-4, atol=1e-4)


# ------------------------------------------------------------------ values --


def test_the_exported_grid_matches_the_numpy_path(case, device_context):
    reference, dlpack = case
    grid = dlpack()
    assert isinstance(grid, commands.DeviceArray)
    tensor = torch.from_dlpack(grid)
    assert tensor.device.type == "cuda"
    assert tensor.dtype == torch.float32
    assert tuple(tensor.shape) == DIMS
    assert_matches(reference(), tensor)


def test_writing_into_a_caller_buffer_matches_the_numpy_path(case, device_context):
    reference, dlpack = case
    buffer = torch.empty(DIMS, dtype=torch.float32, device="cuda")
    returned = dlpack(out=buffer)
    assert returned is buffer, "out= should hand back the caller's own object"
    assert_matches(reference(), buffer)


def test_a_flat_buffer_of_the_right_size_is_accepted(case, device_context):
    """The grid is contiguous, so a 1-D destination is the same memory."""
    reference, dlpack = case
    buffer = torch.empty(NUMEL, dtype=torch.float32, device="cuda")
    dlpack(out=buffer)
    assert_matches(reference().reshape(-1), buffer)


def test_writing_a_batch_slice_leaves_its_neighbours_alone(device_context):
    _, reference, dlpack = CASES[3]
    batch = torch.zeros((3, *DIMS), dtype=torch.float32, device="cuda")
    dlpack(out=batch[1])
    assert_matches(reference(), batch[1])
    assert batch[0].abs().sum().item() == 0.0
    assert batch[2].abs().sum().item() == 0.0


def test_the_grid_trains_a_cuda_model(device_context):
    _, _, dlpack = CASES[3]
    tensor = torch.from_dlpack(dlpack())
    net = torch.nn.Conv3d(1, 2, 3, padding=1).cuda()
    loss = net(tensor.unsqueeze(0).unsqueeze(0)).sum()
    loss.backward()
    assert torch.isfinite(loss).item()


# --------------------------------------------------------------- ownership --


def test_the_grid_outlives_its_producer_and_the_context(device_context):
    """The exported buffer is its own allocation, not a context slot.

    If it came from the reusable device buffers, the two calls below would
    overwrite it and finalize_context() would free it underneath the tensor.
    """
    _, reference, dlpack = CASES[3]
    expected = reference()

    grid = dlpack()
    tensor = torch.from_dlpack(grid)
    del grid
    dlpack()
    dlpack()
    commands.finalize_context()
    assert not commands.context_valid()

    assert_matches(expected, tensor)


def test_two_exports_share_one_allocation(device_context):
    _, _reference, dlpack = CASES[3]
    grid = dlpack()
    first = torch.from_dlpack(grid)
    second = torch.from_dlpack(grid)
    assert first.data_ptr() == second.data_ptr()
    first.fill_(3.0)
    assert second.eq(3.0).all().item()


# ----------------------------------------------------------------- capsule --


@pytest.mark.parametrize(
    ("kwargs", "expected_name"),
    [
        ({"max_version": (1, 0)}, "dltensor_versioned"),
        ({}, "dltensor"),
        ({"max_version": (0, 8)}, "dltensor"),
    ],
)
def test_the_requested_capsule_version_is_honoured(
    kwargs, expected_name, device_context
):
    _, _, dlpack = CASES[3]
    capsule = dlpack().__dlpack__(**kwargs)
    assert expected_name in repr(capsule)
    assert tuple(torch.from_dlpack(capsule).shape) == DIMS


def test_a_capsule_cannot_be_consumed_twice(device_context):
    _, _, dlpack = CASES[3]
    capsule = dlpack().__dlpack__(max_version=(1, 0))
    torch.from_dlpack(capsule)
    with pytest.raises(RuntimeError):
        torch.from_dlpack(capsule)


def test_dlpack_device_reports_this_cuda_device(device_context):
    _, _, dlpack = CASES[3]
    kDLCUDA = 2
    assert dlpack().__dlpack_device__() == (kDLCUDA, torch.cuda.current_device())


@pytest.mark.parametrize(
    "kwargs",
    [{"copy": True}, {"dl_device": (1, 0)}],
    ids=["copy", "other-device"],
)
def test_unsupported_export_requests_are_refused(kwargs, device_context):
    _, _, dlpack = CASES[3]
    with pytest.raises(BufferError):
        dlpack().__dlpack__(**kwargs)


# -------------------------------------------------------------- rejections --


def bad_buffers():
    return {
        "cpu-tensor": (torch.empty(DIMS, dtype=torch.float32), ValueError),
        "float64": (torch.empty(DIMS, dtype=torch.float64, device="cuda"), ValueError),
        "float16": (torch.empty(DIMS, dtype=torch.float16, device="cuda"), ValueError),
        "numpy-array": (np.empty(DIMS, dtype=np.float32), ValueError),
        "too-small": (
            torch.empty((8, 16, 16), dtype=torch.float32, device="cuda"),
            ValueError,
        ),
        "too-large": (
            torch.empty((32, 16, 16), dtype=torch.float32, device="cuda"),
            ValueError,
        ),
        "reshaped": (
            torch.empty((8, 32, 16), dtype=torch.float32, device="cuda"),
            ValueError,
        ),
        "strided-view": (
            torch.empty((16, 16, 32), dtype=torch.float32, device="cuda")[:, :, ::2],
            ValueError,
        ),
        "transposed": (
            torch.empty((16, 16, 32), dtype=torch.float32, device="cuda")
            .narrow(2, 0, 16)
            .transpose(0, 2),
            ValueError,
        ),
        "raw-pointer": (12345, TypeError),
        "none-like-object": (object(), TypeError),
    }


@pytest.mark.parametrize("name", list(bad_buffers()))
def test_an_unusable_out_buffer_raises_instead_of_corrupting_memory(
    name, device_context
):
    buffer, expected = bad_buffers()[name]
    _, _, dlpack = CASES[3]
    with pytest.raises(expected):
        dlpack(out=buffer)


def test_grid_dims_must_hold_three_entries(device_context):
    with pytest.raises(ValueError):
        commands.density_flow_dlpack(
            TRAJ, WEIGHTS_TRAJ, (16, 16), SPACING, CUTOFF, SIGMA, 1
        )


def test_the_context_still_works_after_a_rejected_buffer(device_context):
    """A rejection must not leave the CUDA context or the DLPack import wedged."""
    _, reference, dlpack = CASES[3]
    with pytest.raises(ValueError):
        dlpack(out=torch.empty(DIMS, dtype=torch.float64, device="cuda"))
    assert_matches(reference(), torch.from_dlpack(dlpack()))


# ------------------------------------------------------- framework-neutral --


def test_importing_commands_does_not_pull_in_torch():
    """The whole point of DLPack here: the consumer picks the framework."""
    code = "import sys; import nearl.commands; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_cupy_can_adopt_the_grid(device_context):
    cupy = pytest.importorskip("cupy")
    _, reference, dlpack = CASES[3]
    array = cupy.from_dlpack(dlpack())
    assert array.dtype == cupy.float32
    assert array.shape == DIMS
    assert np.allclose(reference(), cupy.asnumpy(array), rtol=1e-4, atol=1e-4)


def test_a_cupy_buffer_can_be_written_into(device_context):
    cupy = pytest.importorskip("cupy")
    _, reference, dlpack = CASES[3]
    buffer = cupy.empty(DIMS, dtype=cupy.float32)
    dlpack(out=buffer)
    assert np.allclose(reference(), cupy.asnumpy(buffer), rtol=1e-4, atol=1e-4)


# ------------------------------------------------------- protocol fallback --


class LegacyProducer:
    """A pre-1.0 DLPack producer: no ``max_version``, legacy capsule only.

    torch always takes the versioned path, so nothing else here reaches the
    fallback in ``call_dlpack`` or the ``DLManagedTensor`` branch of the import.
    """

    def __init__(self, tensor):
        self.tensor = tensor
        self.streams = []

    def __dlpack_device__(self):
        return self.tensor.__dlpack_device__()

    def __dlpack__(self, stream=None):
        self.streams.append(stream)
        return self.tensor.__dlpack__()


class StreamlessProducer(LegacyProducer):
    """Older still: rejects ``stream`` as well."""

    def __dlpack__(self):
        return self.tensor.__dlpack__()


@pytest.mark.parametrize("producer_type", [LegacyProducer, StreamlessProducer])
def test_a_pre_v1_producer_is_still_accepted(producer_type, device_context):
    _, reference, dlpack = CASES[3]
    buffer = torch.empty(DIMS, dtype=torch.float32, device="cuda")
    producer = producer_type(buffer)
    dlpack(out=producer)
    assert_matches(reference(), buffer)


def test_the_consumer_stream_is_offered_to_the_producer(device_context):
    """DLPack's ordering guarantee: the producer is told which stream we use."""
    _, _, dlpack = CASES[3]
    producer = LegacyProducer(torch.empty(DIMS, dtype=torch.float32, device="cuda"))
    dlpack(out=producer)
    assert len(producer.streams) == 1
    stream = producer.streams[0]
    assert isinstance(stream, int) and stream > 0, (
        "a CUDA consumer must pass a stream token, not None"
    )


@pytest.mark.parametrize("wrap", [lambda t: t, LegacyProducer], ids=["v1", "legacy"])
def test_importing_a_buffer_does_not_leak_its_storage(wrap, device_context):
    """Consuming a capsule means owning it: the deleter has to run.

    torch's deleter holds an ATen tensor handle rather than a Python reference,
    so a missing deleter call is invisible to refcounts -- it shows up as
    storage the caching allocator can never reclaim.
    """
    _, _, dlpack = CASES[3]

    def one_round():
        buffer = torch.empty(DIMS, dtype=torch.float32, device="cuda")
        dlpack(out=wrap(buffer))
        del buffer

    for _ in range(5):
        one_round()  # settle the allocator before taking a baseline
    gc.collect()
    before = torch.cuda.memory_allocated()
    for _ in range(200):
        one_round()
    gc.collect()
    assert torch.cuda.memory_allocated() == before


@pytest.mark.parametrize("obs,agg", [(4, 1), (13, 9)])
def test_invalid_type_leaves_output_untouched(obs, agg):
    out = torch.full(DIMS, 17.0, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="type is not supported"):
        commands.marching_observer_dlpack(
            TRAJ, WEIGHTS_TRAJ, DIMS, SPACING, CUTOFF, obs, agg, out=out
        )
    assert torch.all(out == 17.0)


@pytest.mark.skipif(
    os.environ.get("NEARL_TEST_CUDA_OOM") != "1",
    reason="Requires an idle, dedicated CUDA device with at most 8 GiB",
)
@pytest.mark.parametrize("channels", [4, 1])
@pytest.mark.parametrize("persistent", [False, True])
def test_density_oom_recovery(channels, persistent, device_context):
    """Run on a dedicated GPU because mem_get_info measures the entire device."""
    if not persistent:
        commands.finalize_context()
    frames, atoms = 32767, 16
    dims = np.array([32, 32, 64], dtype=np.int32)
    coords = np.zeros((frames, atoms, 3), dtype=np.float32)
    weights = np.ones((channels, frames * atoms), dtype=np.float32)
    out = torch.ones((channels, 1, *dims), dtype=torch.float32, device="cuda")
    mib = 1 << 20
    free, total = torch.cuda.mem_get_info()
    scratch = frames * int(np.prod(dims)) * 4
    if total > 8192 * mib or not 256 * mib < free < scratch - 128 * mib:
        pytest.skip("Need space for the inputs but not the trajectory grid")

    for attempt in range(3):
        before = torch.cuda.mem_get_info()[0]
        with pytest.raises(RuntimeError, match="cudaErrorMemoryAllocation"):
            if channels == 1:
                commands.density_flow_dlpack(
                    coords, weights[0], dims, 1.0, 2.0, 1.0, 1, out=out[0, 0]
                )
            else:
                commands.all_actions._density_channels_into(
                    coords, weights, dims, 1.0, 2.0, 1.0, 1, out, 1, 0
                )
        after = torch.cuda.mem_get_info()[0]
        # A persistent context retains the first input allocation for reuse.
        if not persistent or attempt > 0:
            assert before - after < weights[0].nbytes

    # The same process and caller-owned output must still work after an OOM.
    weights.fill(0)
    commands.density_flow_dlpack(
        coords[:1], weights[0, :atoms], dims, 1.0, 2.0, 1.0, 1, out=out[0, 0]
    )
    assert torch.count_nonzero(out[0, 0]) == 0


def _deferred_flow():
    return commands.all_actions._dispatch_density_flow(
        TRAJ, WEIGHTS_TRAJ, np.asarray(DIMS, dtype=np.int32), SPACING, CUTOFF, SIGMA, 1
    )


@pytest.mark.parametrize("operation", [*IDS, "group"])
def test_pending_result_excludes_device_commands(device_context, operation):
    # Finish GPU work without collecting the output. This checks ownership
    # deterministically and avoids relying on the timing of an H2D transfer.
    expected = CASES[3][1]()
    grouped = operation == "group"
    buffer = torch.full((4, 1, *DIMS) if grouped else DIMS, -7.0, device="cuda")
    producer = LegacyProducer(buffer)
    pending = _deferred_flow()
    torch.cuda.synchronize()
    try:
        with pytest.raises(RuntimeError, match="previous CUDA result"):
            if grouped:
                commands.all_actions._density_channels_into(
                    TRAJ,
                    np.stack([WEIGHTS_TRAJ] * 4),
                    np.asarray(DIMS, dtype=np.int32),
                    SPACING,
                    CUTOFF,
                    SIGMA,
                    1,
                    producer,
                    1,
                    0,
                )
            else:
                CASES[IDS.index(operation)][2](out=producer)
        assert not producer.streams
        assert torch.all(buffer == -7)
    finally:
        actual = pending.result()
    assert_matches(expected, actual.reshape(DIMS))
    # A cached result no longer owns the context.
    assert_matches(expected, torch.from_dlpack(CASES[3][2]()))
    np.testing.assert_array_equal(pending.result(), actual)


@pytest.mark.parametrize("initialized", [False, True])
def test_device_import_excludes_overlapping_calls_and_releases_on_error(
    device_context, initialized
):
    if not initialized:
        commands.finalize_context()
    entered = threading.Event()
    resume = threading.Event()

    class PausedProducer:
        def __dlpack_device__(self):
            entered.set()
            assert resume.wait(timeout=10)
            raise ValueError("aborted import")

        def __dlpack__(self, **kwargs):
            raise AssertionError("unexpected export")

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(CASES[3][2], out=PausedProducer())
        try:
            assert entered.wait(timeout=10)
            if not initialized:
                with pytest.raises(RuntimeError, match="CUDA"):
                    commands.init_context()
            for call in (_deferred_flow, CASES[0][2], commands.finalize_context):
                with pytest.raises(RuntimeError, match="CUDA"):
                    call()
        finally:
            resume.set()
        with pytest.raises(ValueError, match="aborted import"):
            future.result(timeout=10)
    assert commands.context_valid() == initialized
    assert_matches(CASES[3][1](), torch.from_dlpack(CASES[3][2]()))


def test_abandoned_dispatch_releases_device_access(device_context):
    pending = _deferred_flow()
    del pending
    gc.collect()
    assert_matches(CASES[3][1](), torch.from_dlpack(CASES[3][2]()))


def test_collect_on_another_thread_then_reuse_context(device_context):
    expected = CASES[3][1]()
    pending = _deferred_flow()
    with ThreadPoolExecutor(max_workers=1) as pool:
        actual = pool.submit(pending.result).result(timeout=10)
    assert_matches(expected, actual.reshape(DIMS))
    assert_matches(expected, torch.from_dlpack(CASES[3][2]()))


def test_collect_before_custom_query_with_inherited_run(device_context):
    from types import SimpleNamespace

    from nearl.features import Feature
    from nearl.featurizer import _run_prepared_tasks

    class CustomQuery(Feature):
        def query(self):
            CASES[3][2]()
            return COORDS, WEIGHTS_FRAME

    feature = CustomQuery(dims=DIMS, spacing=SPACING, cutoff=CUTOFF, sigma=SIGMA)
    tasks = [(feature, ()), (feature, ())]
    results = _run_prepared_tasks(
        SimpleNamespace(FRAMESLICES=[slice(None)]), tasks, [(0, 0)] * 2
    )
    for result in results:
        assert_matches(CASES[0][1](), result)
