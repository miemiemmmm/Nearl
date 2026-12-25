"""Assemble complete samples on the consumer before handing off owned batches."""

from contextlib import closing
from math import prod

import numpy as np

from .io.writers import DLPackWriter, HDF5Writer, ResultBatch
from .pipeline import AsyncWriter
from .profiling import annotate


class BatchOutputManager:
    def __init__(self, channels, writer):
        self.schema = {f.outkey: f for f in channels}
        if not channels or any(not isinstance(k, str) or not k for k in self.schema):
            raise ValueError("Batched output requires named features")
        self.channels = tuple(channels)
        self.writer = writer
        self.limit = getattr(writer, "max_batch_bytes", None)
        self.size = 1 if self.limit else writer.batch_size
        self.arrays = {}
        self.layout = {}
        self.locations = []
        self.column = 0
        self.offset = 0

        self.groups = {}

    @property
    def device(self):
        return self if isinstance(self.writer, DLPackWriter) else None

    def density_into(self, task):
        import torch

        from . import commands

        first, (coords, _) = task[0]
        keys = tuple(f.outkey for f, _ in task)
        shape = tuple(first.dims)
        bindings = vars(commands.all_actions)
        if (
            "_density_channels_into" not in bindings
            or commands.density_flow_dlpack is not commands._DENSITY_FLOW_DLPACK
            or "density_flow_dlpack" not in bindings
            or bindings["density_flow_dlpack"]
            is not bindings.get("_native_density_flow_dlpack")
            or self.size * len(keys) * prod(first.dims.tolist()) > 2**31 - 1
        ):
            return False
        if torch.cuda.current_device() != self.writer.device.index:
            raise RuntimeError("Current CUDA device changed since writer creation")
        for index, (feature, _) in enumerate(task, self.column):
            if feature is not self.channels[index]:
                raise RuntimeError("Unexpected feature order")
        if keys not in self.groups:
            # A previous row may have used individual commands for this group.
            if any(k in self.arrays for k in keys):
                return False
            data = torch.empty(
                (len(keys), self.size, *shape),
                dtype=torch.float32,
                device=self.writer.device,
            )
            self.groups[keys] = data
            # Import disjoint slices separately so an in-place operation on
            # one channel cannot invalidate another channel's autograd history.
            self.arrays.update(
                (k, torch.from_dlpack(v)) for k, v in zip(keys, data.unbind())
            )
        for key in keys:
            self._check_layout(key, shape, torch.float32)
        first._measure(
            commands.all_actions._density_channels_into,
            coords,
            np.stack([args[1] for _, args in task]),
            first.dims,
            float(first.spacing),
            float(first.cutoff),
            float(first.sigma),
            int(first.agg),
            self.groups[keys],
            self.size,
            len(self.locations),
        )
        self.column += len(task)
        return True

    def _check_layout(self, key, shape, dtype):
        layout = (tuple(shape), dtype)
        if self.layout.setdefault(key, layout) != layout:
            raise ValueError(f"Output shape or dtype changed for {key}")

    def run_into(self, feature, queried):
        import torch

        if feature is not self.channels[self.column]:
            raise RuntimeError("Unexpected feature order")
        key = feature.outkey

        def reserve(shape, dtype):
            self._check_layout(key, shape, dtype)
            if key not in self.arrays:
                self.arrays[key] = torch.empty(
                    (self.size, *shape), dtype=dtype, device=self.writer.device
                )
            return self.arrays[key][len(self.locations)]

        self.writer._compute(feature, queried, reserve)
        self.column += 1

    def submit(self, feature, result):
        if feature is not self.channels[self.column]:
            raise RuntimeError("Unexpected feature order")
        key = feature.outkey
        value = np.asarray(result)
        if isinstance(self.writer, HDF5Writer) and value.dtype != np.float32:
            # HDF5 has always accepted mixed numeric scalar types.
            value = value.astype(np.float32)
        self._check_layout(key, value.shape, value.dtype)
        if key not in self.arrays:
            self.arrays[key] = np.empty((self.size, *value.shape), dtype=value.dtype)
        self.arrays[key][len(self.locations)] = value
        self.column += 1

    def finish_task(self, location):
        if self.column == len(self.channels):
            # Measure the first complete sample before reserving a grid batch.
            if self.limit and not self.locations and not self.offset:
                row_bytes = sum(array.nbytes for array in self.arrays.values())
                self.size = min(
                    self.writer.batch_size, max(1, self.limit // max(1, row_bytes))
                )
                if self.size > 1:
                    for key, first in self.arrays.items():
                        data = np.empty(
                            (self.size, *first.shape[1:]), dtype=first.dtype
                        )
                        data[0] = first[0]
                        self.arrays[key] = data
            self.locations.append(location)
            self.column = 0
            if len(self.locations) == self.size:
                return self.take()
        return None

    def take(self):
        if self.column:
            raise RuntimeError("Incomplete feature sample")
        count = len(self.locations)
        if not count:
            return None
        batch = ResultBatch(
            {key: data[:count] for key, data in self.arrays.items()},
            np.arange(self.offset, self.offset + count),
            *np.asarray(self.locations, dtype=np.int64).T,
        )
        self.groups.clear()
        self.offset += count
        self.arrays = {}
        self.locations = []
        return batch

    def drain(self, batches, capacity):
        # Once a backend fails, drain the queue without writing subsequent rows.
        # This lets a blocked submitter wake and close the producer generator.
        if capacity < 1:
            raise ValueError("writer_capacity must be positive for batch writers")
        failed = False

        @annotate("writer.batch", category="dump")
        def write(batch):
            nonlocal failed
            if not failed:
                try:
                    self.writer.write_batch(batch)
                except Exception:
                    failed = True
                    raise

        with closing(self.writer), closing(batches):
            self.writer.open(self.schema)
            with closing(AsyncWriter(write, capacity=capacity)) as queue:
                try:
                    for batch in batches:
                        if failed:
                            break
                        queue.submit(batch)
                except Exception:
                    # Keep completed rows but never publish a partial sample.
                    if not failed and self.locations:
                        self.column = 0
                        queue.submit(self.take())
                    raise
            self.writer.flush()
