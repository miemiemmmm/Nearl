"""Plan contiguous native operations once per producer, preserving channel order."""

from itertools import groupby

from ._defaults import enabled
from ._shared import can_batch_density, density_batch
from .features import DensityFlow
from .profiling import nvtx_range


class _DensityBatch(tuple):
    """A contiguous run from a materialized shared query, rechecked at dispatch."""


class ExecutionPlan:
    def __init__(self, features):
        self.features = features
        self.ranges = []
        if not enabled("NEARL_BATCH_DENSITY"):
            return

        # Exact types only. Never regroup across an intervening operation.
        start = 0
        for density, group in groupby(features, lambda f: type(f) is DensityFlow):
            stop = start + sum(1 for _ in group)
            if density and 4 <= stop - start <= 8:
                self.ranges.append((start, stop))
            start = stop

    def tasks(self, row):
        """Keep custom queries lazy and unbatched, even if they yield equal arrays."""
        if not self.ranges or not isinstance(row, list):
            yield from zip(self.features, row)
            return
        index = 0
        for start, stop in self.ranges:
            while index < start:
                yield self.features[index], row[index]
                index += 1
            batch = _DensityBatch(zip(self.features[start:stop], row[start:stop]))
            if can_batch_density(batch):
                yield batch
            else:
                yield from batch
            index = stop
        while index < len(row):
            yield self.features[index], row[index]
            index += 1


def execute(item, submit, device=None):
    """Run a single task or an atomic multi-producer sample on the CUDA consumer."""
    for task in item if isinstance(item, list) else (item,):
        if isinstance(task, _DensityBatch) and device is not None:
            if can_batch_density(task) and device.density_into(task):
                continue
        elif isinstance(task, _DensityBatch):
            with nvtx_range("density.batch", category="compute"):
                grids = density_batch(task)
            if grids is not None:
                for (feature, _), grid in zip(task, grids):
                    submit(feature, grid)
                continue
        for feature, queried in task if isinstance(task, _DensityBatch) else (task,):
            with nvtx_range("feature.run", category="compute"):
                if device is not None:
                    device.run_into(feature, queried)
                    continue
                result = feature.run(*queried)
            submit(feature, result)
