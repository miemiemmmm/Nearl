"""One extendible float32 dataset per channel, written in aligned slices."""

import logging
import os
from operator import index

import h5py
import numpy as np

from .base import BaseWriter


class HDF5Writer(BaseWriter):
    """Append whole batches. Optional reservation grows by at most one extra batch."""

    def __init__(
        self,
        outfile,
        batch_size=16,
        *,
        compression=None,
        preallocate=False,
        chunk_rows=1,
        max_batch_bytes=2 << 20,
    ):
        super().__init__(batch_size)
        self.outfile = os.fsdecode(outfile)
        self.max_batch_bytes = index(max_batch_bytes)
        if self.max_batch_bytes < 1:
            raise ValueError("max_batch_bytes must be positive")
        self.chunk_rows = index(chunk_rows)
        if self.chunk_rows < 1:
            raise ValueError("chunk_rows must be positive")
        self.compression = compression
        self.preallocate = preallocate
        self.handle = None

    def open(self, schema):
        self.schema = schema
        self.datasets = {}
        self.stop = None
        self.handle = h5py.File(self.outfile, "a")

    def _prepare(self, batch):
        start = None
        for key in self.schema:
            shape = batch[key].shape[1:]
            if key in self.handle:
                ds = self.handle[key]
                if (
                    not isinstance(ds, h5py.Dataset)
                    or ds.shape[1:] != shape
                    or ds.dtype != np.float32
                    or ds.chunks is None
                ):
                    raise ValueError(f"Incompatible dataset: {key}")
                if any(ds.id == other.id for other in self.datasets.values()):
                    raise ValueError(f"Aliased dataset: {key}")
                self.datasets[key] = ds
                length = len(ds)
            else:
                length = 0
            if start is not None and length != start:
                raise ValueError("Existing feature datasets are not aligned")
            start = length
        for key, feature in self.schema.items():
            if key in self.datasets:
                continue
            shape = batch[key].shape[1:]
            opts = {}
            if (
                self.chunk_rows == 1
                and feature.outshape is None
                and h5py.version.version_tuple[:2] >= (3, 8)
            ):
                opts["rdcc_nbytes"] = 1
            if self.compression is not None:
                opts["compression"] = self.compression
                if self.compression == "gzip" and feature.hdf_compress_level:
                    opts["compression_opts"] = feature.hdf_compress_level
            elif feature.hdf_compress_level or feature.outshape is not None:
                opts.update(
                    compression="gzip", compression_opts=feature.hdf_compress_level
                )
            self.datasets[key] = self.handle.create_dataset(
                key,
                shape=(0, *shape),
                maxshape=(None, *shape),
                dtype=np.float32,
                chunks=True
                if feature.outshape is not None
                else (self.chunk_rows, *shape),
                **opts,
            )
        self.stop = start

    @staticmethod
    def _cast_row(key, value):
        # Feature.dump repairs infinities in the source dtype only when the
        # same row contains NaN. Float32 grids use the batched check below.
        if np.issubdtype(value.dtype, np.inexact) and np.isnan(value).any():
            logging.getLogger(__name__).warning("Replacing NaNs in %s", key)
            value = np.nan_to_num(value)
        return value.astype(np.float32)

    def write_batch(self, batch):
        if self.stop is None:
            self._prepare(batch)
        stop = self.stop + len(batch.sample_ids)
        for key, ds in self.datasets.items():
            data = batch[key]
            if np.isnan(data).any():
                logging.getLogger(__name__).warning("Replacing NaNs in %s", key)
                # Match Feature.dump: replace nonfinite values only in rows
                # that contain a NaN, leaving other rows untouched.
                mask = np.isnan(data).reshape(len(data), -1).any(axis=1)
                data = data.copy()
                data[mask] = np.nan_to_num(data[mask])
            if len(ds) < stop:
                target = stop + len(batch.sample_ids) if self.preallocate else stop
                ds.resize(target, axis=0)
            ds[self.stop : stop] = np.asarray(data, dtype=np.float32)
        self.stop = stop

    def flush(self):
        self.handle.flush()

    def close(self):
        if self.handle is not None:
            try:
                # Trim spare capacity and roll back a partially written batch.
                if self.stop is not None:
                    for ds in self.datasets.values():
                        if len(ds) > self.stop:
                            ds.resize(self.stop, axis=0)
            finally:
                self.handle.close()
                self.handle = None
                self.datasets = {}
