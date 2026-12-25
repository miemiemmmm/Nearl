"""Optional CUDA output. Import torch only on explicit use."""

from types import ModuleType

import numpy as np

from .base import MemoryWriter


class DLPackWriter(MemoryWriter):
    """Retain PyTorch CUDA batches on the current GPU, or stream via iter_batches."""

    def __init__(self, batch_size=16):
        super().__init__(batch_size)
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("DLPackWriter requires CUDA-enabled PyTorch")
        self.device = torch.device("cuda", torch.cuda.current_device())

    def __getitem__(self, key):
        import torch

        if not self.batches:
            raise KeyError(key)
        return torch.cat([batch[key] for batch in self.batches])

    def _compute(self, feature, queried, reserve):
        import torch

        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("Current CUDA device changed since writer creation")
        operation = _direct_operation(feature)
        if operation is None or (operation == "frame_voxelize" and not len(queried[0])):
            value = feature.run(*queried)
            if not isinstance(value, torch.Tensor):
                value = torch.from_numpy(np.array(value, order="C"))
            reserve(value.shape, value.dtype).copy_(value)
            return

        from ... import commands

        target = reserve(tuple(feature.dims), torch.float32)
        args = (feature.dims, feature.spacing, feature.cutoff)
        if operation == "marching_observer":
            args += (feature.obs, feature.agg)
        elif operation == "density_flow":
            args += (feature.sigma, feature.agg)
        else:
            args += (feature.sigma,)
        feature._measure(
            getattr(commands, operation + "_dlpack"), *queried, *args, target
        )


def _direct_operation(feature):
    """Never bypass custom run, timing, Python command or native binding hooks."""
    from ... import commands, features

    cls = type(feature)
    run = getattr(feature.run, "__func__", None)
    if getattr(feature._measure, "__func__", None) is not features._BUILTIN_MEASURE:
        return None
    if (
        cls in (features.DensityFlow, features.MarchingObservers)
        and run is features._BUILTIN_RUNS[cls]
    ):
        name = "density_flow" if cls is features.DensityFlow else "marching_observer"
    elif cls in features._BUILTIN_CACHES and run is features._BUILTIN_GRID_RUN:
        name = "frame_voxelize"
    else:
        return None
    if getattr(commands, name) is not getattr(commands, "_" + name.upper()):
        return None
    if not isinstance(commands.all_actions, ModuleType):
        return None
    bindings = vars(commands.all_actions)
    if name not in bindings or bindings[name] is not bindings.get("_native_" + name):
        return None
    return name
