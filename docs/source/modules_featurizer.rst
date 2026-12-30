
.. _module_featurizer: 

Featurizer
----------

CUDA input preparation
~~~~~~~~~~~~~~~~~~~~~~

Both ``run()`` and ``loop_by_residue()`` prepare the next task's input while the
previous CUDA task runs. They collect the previous result before dispatching the
next task, so the shared buffers cannot be overwritten while in use. This applies
to ordinary voxel features, density flow, and marching observers. Features with
custom ``run()`` implementations keep their existing synchronous behavior.

The shared ``DeviceContext`` retains device buffers, pinned input staging buffers,
and one pinned output buffer on its CUDA stream. Collection copies the completed
output into ordinary NumPy memory, so result arrays do not retain CUDA-pinned memory.

.. _execution-options:

Automatic execution
~~~~~~~~~~~~~~~~~~~

By default, compatible built-in dynamic channels with explicit focal points
share spatial queries. Nearl checks the effective selection, residue expansion,
grid geometry and padding. Custom queries retain per-feature execution.
Single-channel windows do not start helper threads.

Set execution switches before running a featurizer. For each of
``NEARL_SHARED_QUERY``, ``NEARL_BATCH_DENSITY`` and ``NEARL_NATIVE_CHEM``,
an unset variable, ``auto`` or ``1`` allows the guarded fast path.
Set ``0`` to disable it. Disabling shared queries also prevents density
batching. To reproduce the earlier defaults:

.. code-block:: bash

   export NEARL_SHARED_QUERY=0
   export NEARL_BATCH_DENSITY=0
   export NEARL_NATIVE_CHEM=0
   export NEARL_QUERY_THREADS=1

``NEARL_QUERY_THREADS`` defaults to ``auto``, up to four threads per
producer, capped by the available CPUs and the number of observer-frame
pairs when the pool starts. Explicit limits from 1 to 8 include the
producer itself. Each producer lazily starts helpers and reuses them across
windows. Nearl divides the available CPUs among active producers, using CPU
affinity where available. CPU quotas and other applications can further
limit the resources available. Set ``NEARL_QUERY_THREADS=1`` on single-CPU containers or when running many processes.

Workers split the observer and frame pairs within a batch. Each pair preserves
atom order and the original selection and residue expansion rules. Chemistry
callbacks and CUDA dispatch stay on their original threads. More workers can
help host-bound workloads. Measure end-to-end time as well as query time,
especially for small windows or GPU-bound grids.

Density channel batching
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With a compatible CUDA extension, ``Featurizer.run()`` batches contiguous
runs of compatible density channels automatically. Four to
eight built-in DensityFlow channels must share the same coordinates, grid,
cutoff, sigma and aggregation. Other operations retain their original order
and use per-feature dispatch. Packed weights and outputs together are limited
to 32 MiB per batch, excluding scratch, queue and allocator overhead.

The consumer uploads coordinates once, runs the existing kernels in stream
order and collects the sample in one transfer. The writer still receives
one grid per channel. This can save time on small grids with many channels.
A single-producer prefetch slot holds a whole eligible sample when batched.
Output backend selection is unchanged.

.. automodule:: nearl.featurizer
   :members:
   :undoc-members:
   :show-inheritance:

.. _batch-writers:

Batch writers
~~~~~~~~~~~~~

Pass a writer separately from the configuration dictionary. Register features,
focus points and trajectories as usual and call engine.run().

.. code-block:: python

    from nearl.featurizer import Featurizer
    from nearl.io import HDF5Writer, MemoryWriter

    params = dict(dimensions=8, spacing=1.5, sigma=1, cutoff=3, time_window=33)
    disk = Featurizer(params, writer=HDF5Writer("grids.h5", batch_size=32))

    memory = MemoryWriter(batch_size=16)
    engine = Featurizer(params, writer=memory)
    # After engine.run(), memory["mass"] concatenates rows for outkey="mass".

MemoryWriter retains every batch for the latest run. To stream with bounded
memory, use the iterator instead of run. Close it when leaving early.

.. code-block:: python

    from contextlib import closing

    with closing(engine.iter_batches()) as batches:
        for batch in batches:
            consume(batch["mass"], batch.trajectory_ids, batch.frame_indices)

Every ResultBatch contains one array per nonempty, unique output key, with a
leading sample axis. Sample IDs count from zero in consumption order. Trajectory
IDs index the loader, frame indices identify the first frame of the window and
observer indices refer to that window (-1 without focus points). Multi-producer
order may vary. All columns of one sample stay together. The iterator skips
writer callbacks. If computation fails, it yields any remaining complete
samples before raising the original exception on the next iteration.
Only one stream or run may use a writer at a time.

HDF5Writer appends aligned float32 datasets, one slice per channel per batch.
Use a single writer per file. Existing datasets must have matching shapes,
types and sample counts. The default grid chunk contains one sample. Set
chunk_rows to tune reads, compression to select a filter, or preallocate=True
to reserve one extra batch and trim it on close. A process crash can leave
unused reserved rows. Explicit gzip compression honors a nonzero feature
compression level. Batch size is a row limit. The default max_batch_bytes
of 2 MiB also limits HDF5 buffering, with a minimum of one complete sample.
The default writer queue holds two batches. On a handled write failure the
writer attempts to trim the incomplete batch. This is not a transaction.

Without a writer, existing outfile configuration and Feature.dump hooks work
as before. With HDF5Writer, a custom dump triggers a warning and per-feature
output for the whole run. Use the existing outfile API for loop_by_residue.
Memory and custom batch writers receive the feature results directly, without
calling dump. They require a fixed shape and dtype per key. NullWriter discards
packed batches for benchmarking.

To add a backend, subclass nearl.io.BaseWriter. Implement write_batch(batch)
and optionally open(schema), flush() and close(). The schema maps output keys
to feature instances. Read only their configuration. The main thread opens
and closes the backend. A single worker handles write_batch with backpressure.

.. _cuda-batches:

PyTorch CUDA batches
~~~~~~~~~~~~~~~~~~~~

Use DLPackWriter with a CUDA build of Nearl and CUDA-enabled PyTorch. Choose
the device before creating the writer and Featurizer. Keep the same device
and a single CUDA consumer throughout the run. Collect any deferred CUDA
result before starting another command or closing the context. Overlapping
commands raise RuntimeError before accessing shared buffers.

.. code-block:: python

    from contextlib import closing
    from nearl.io import DLPackWriter
    from nearl.featurizer import Featurizer

    engine = Featurizer(params, writer=DLPackWriter(batch_size=16))
    # Register features, focus and loader as for MemoryWriter.
    with closing(engine.iter_batches()) as batches:
        for batch in batches:
            grid = batch["density"]  # PyTorch CUDA tensor, also exports DLPack
            train_step(grid)

Each batch owns its storage. The next batch never overwrites it. Drop references
after use to bound GPU memory. Holding a slice can retain the entire packed
batch. As with MemoryWriter, run() retains all batches and indexing the writer
concatenates them into a new allocation. Sample metadata stays on the CPU.

Built-in voxelization, density and marching commands write into float32 CUDA
storage and synchronize before returning. Compatible grouped densities share
one coordinate upload when the shared query and batch density options are on.
Custom run hooks still execute. Their numeric NumPy results are copied to the
GPU and must have a consistent shape and PyTorch-supported dtype. Values are
returned raw, including NaNs. Check finiteness in the consumer if needed.
This path avoids host readback of supported grids. Small grids can still be
faster with MemoryWriter and a batched upload. Compare on your workload with
``python benchmarks/output.py --torch`` using the local build on PYTHONPATH.
