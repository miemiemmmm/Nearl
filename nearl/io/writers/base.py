"""Output contracts for aligned, fixed-shape feature batches."""

from contextlib import contextmanager
from dataclasses import dataclass
from operator import index
from threading import Lock

import numpy as np

_ownership = Lock()


@dataclass(frozen=True)
class ResultBatch:
    """Owned arrays in consumer order, indexed by feature output key.

    Trajectory IDs are loader indices, frames are window starts and observer
    indices are local to the window (-1 for focus-independent features).
    """

    arrays: dict
    sample_ids: np.ndarray
    trajectory_ids: np.ndarray
    frame_indices: np.ndarray
    observer_indices: np.ndarray

    def __getitem__(self, key):
        return self.arrays[key]


class BaseWriter:
    """Subclass write_batch to consume complete batches on a single writer thread."""

    def __init__(self, batch_size=16):
        self.batch_size = index(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

    @contextmanager
    def _session(self):
        # Only the ownership transition is serialized. Do not hold a lock
        # while yielding a batch, running callbacks or doing I/O.
        with _ownership:
            if getattr(self, "_active", False):
                raise RuntimeError("Writer already has an active stream or run")
            self._active = True
        try:
            yield
        finally:
            with _ownership:
                self._active = False

    def open(self, schema):
        """Prepare for a run given a mapping from output keys to features."""

    def write_batch(self, batch):
        raise NotImplementedError

    def flush(self):
        """Publish outstanding writes."""

    def close(self):
        """Release resources, including after an error."""


class MemoryWriter(BaseWriter):
    """Retain the latest run. Index by output key to concatenate its batches."""

    def __init__(self, batch_size=16):
        super().__init__(batch_size)
        self.batches = []

    def open(self, schema):
        self.batches.clear()

    def write_batch(self, batch):
        self.batches.append(batch)

    def __getitem__(self, key):
        if not self.batches:
            raise KeyError(key)
        return np.concatenate([batch[key] for batch in self.batches])


class NullWriter(BaseWriter):
    """Discard batches after packing, without retaining results or opening a file."""

    def write_batch(self, batch):
        pass
