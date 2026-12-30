"""Reject unsafe CUDA index ranges before allocating buffers or launching work."""

import numpy as np
import pytest

cuda = pytest.importorskip("nearl.all_actions")


@pytest.mark.parametrize("shape", [(), (2,), (2, 3, 1), (3, 0)])
def test_invalid_aggregation_shape(shape):
    with pytest.raises(ValueError, match=r"frames|grid points"):
        cuda.aggregate(np.zeros(shape, np.float32), 1)


def test_aggregation_frame_limit_and_empty_series():
    with pytest.raises(RuntimeError, match="exceeds the maximum"):
        cuda.aggregate(np.zeros((65536, 1), np.float32), 1)
    np.testing.assert_array_equal(
        cuda.aggregate(np.empty((0, 3), np.float32), 1), np.zeros(3)
    )


@pytest.mark.parametrize("dispatch", [cuda.aggregate, cuda._dispatch_aggregate])
def test_aggregation_index_overflow(dispatch):
    # A broadcast view must fail before conversion to contiguous float32 (8 GiB).
    series = np.broadcast_to(np.float32(0), (65535, 32769))
    with pytest.raises(ValueError, match="index range"):
        dispatch(series, 1)


@pytest.mark.parametrize("cutoff", [645.0, 646.0, 1e30])
def test_normalization_index_overflow(cutoff):
    # An integral center at radius 645 spans 1291**3 points even on a 1³ grid.
    xyz = np.zeros((1, 3), np.float32)
    weights = np.ones(1, np.float32)
    grid = ((1, 1, 1), 1.0, cutoff, 1.0)
    frame = (xyz, weights, *grid)
    traj = (xyz[None], weights, *grid, 1)
    channels = (xyz[None], weights[None], *grid, 1)
    for call, args in [
        (cuda.frame_voxelize, (*frame, False)),
        (cuda.frame_voxelize_dlpack, frame),
        (cuda.density_flow, traj),
        (cuda.density_flow_dlpack, traj),
        (cuda._density_channels, channels),
        (cuda._density_channels_into, (*channels, None, 1, 0)),
    ]:
        with pytest.raises(ValueError, match="normalization box"):
            call(*args)


def test_large_observer_cutoff_and_strided_aggregation():
    # Observers never enumerate a padded Gaussian normalization box.
    xyz = np.zeros((1, 3), np.float32)
    result = cuda.frame_observation(
        xyz, np.ones(1, np.float32), (1, 1, 1), 1.0, 646.0, 1
    )
    np.testing.assert_array_equal(result, 1)
    series = np.arange(24, dtype=np.float64).reshape(4, 6)[:, ::2]
    np.testing.assert_array_equal(cuda.aggregate(series, 1), series.mean(axis=0))


def test_normalization_limits_before_output_allocation():
    xyz = np.empty((0, 3), np.float32)
    weights = np.empty(0, np.float32)
    # No kernel is launched for an empty neighborhood.
    result = cuda.frame_voxelize(xyz, weights, (1, 1, 1), 1.0, 646.0, 1.0, False)
    np.testing.assert_array_equal(result, 0)
    # A zero-weight atom exercises the guard without enumerating billions of points.
    xyz = np.zeros((1, 3), np.float32)
    weights = np.zeros(1, np.float32)
    cutoff = np.nextafter(np.float32(645), np.float32(0))
    result = cuda.frame_voxelize(xyz, weights, (1, 1, 1), 1.0, cutoff, 1.0, False)
    np.testing.assert_array_equal(result, 0)
    with pytest.raises(ValueError, match="Padded grid"):
        cuda.frame_voxelize(xyz, weights, (2**31 - 1, 1, 1), 1.0, 1.0, 1.0, False)


def test_aggregation_array_likes():
    np.testing.assert_array_equal(cuda.aggregate([[1, 2], [3, 4]], 1), [2, 3])
    pending = cuda._dispatch_aggregate(((1, 2), (3, 4)), 1)
    np.testing.assert_array_equal(pending.result(), [2, 3])


@pytest.mark.parametrize("dispatch", [cuda.aggregate, cuda._dispatch_aggregate])
@pytest.mark.parametrize("series", [np.array([["bad"]]), [[object()]]])
def test_aggregation_conversion_type_error(dispatch, series):
    with pytest.raises(TypeError):
        dispatch(series, 1)
