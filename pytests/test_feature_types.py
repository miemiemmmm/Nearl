"""These binding tests run on the CUDA build runner without a GPU."""

import numpy as np
import pytest

from nearl._feature_types import SUPPORTED_AGGREGATION, SUPPORTED_OBSERVATION

actions = pytest.importorskip("nearl.all_actions")


@pytest.mark.parametrize(
    "native, configured",
    [
        (actions.ObservableType, SUPPORTED_OBSERVATION),
        (actions.AggregationType, SUPPORTED_AGGREGATION),
    ],
)
def test_configuration_ids_match_native_enums(native, configured):
    assert {
        name.lower(): int(member) for name, member in native.__members__.items()
    } == configured


XYZ = np.zeros((1, 3), dtype=np.float32)
TRAJ = XYZ[None]
WEIGHTS = np.ones(1, dtype=np.float32)
GRID = (np.array([4, 4, 4], dtype=np.int32), 1.0, 2.0)


@pytest.mark.parametrize(
    "name,args,invalid",
    [
        ("frame_observation", (XYZ, WEIGHTS, *GRID, 4), "observable"),
        ("marching_observer", (TRAJ, WEIGHTS, *GRID, 10, 1), "observable"),
        ("marching_observer", (TRAJ, WEIGHTS, *GRID, 13, 9), "aggregation"),
        ("density_flow", (TRAJ, WEIGHTS, *GRID, 1.0, -1), "aggregation"),
        ("aggregate", (XYZ, 0), "aggregation"),
    ],
)
def test_bad_ids_fail_before_device_or_output_access(name, args, invalid):
    before = actions.context_valid()
    for prefix in ("", "_dispatch_"):
        with pytest.raises(ValueError, match=invalid):
            getattr(actions, prefix + name)(*args)
    if name != "aggregate":
        # A sentinel without __dlpack__ would raise if the output were accessed.
        with pytest.raises(ValueError, match=invalid):
            getattr(actions, name + "_dlpack")(*args, out=object())
    assert actions.context_valid() == before


@pytest.mark.parametrize(
    "obs,agg",
    [
        (13, 1),
        (np.int32(13), np.int64(1)),
        (actions.ObservableType.DENSITY, actions.AggregationType.MEAN),
    ],
)
def test_valid_ids_reach_grid_validation(obs, agg):
    # A bad grid lets us test argument conversion without launching a kernel.
    with pytest.raises(ValueError, match="grid dimensions"):
        actions.marching_observer(
            TRAJ, WEIGHTS, np.zeros(3, dtype=np.int32), 1.0, 2.0, obs, agg
        )
