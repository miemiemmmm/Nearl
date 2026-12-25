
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

Native query workers (experimental)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set these environment variables before running a featurizer with compatible
built-in dynamic channels and explicit focal points.

.. code-block:: bash

   export NEARL_SHARED_QUERY=1
   export NEARL_QUERY_THREADS=4

The default is one thread per CPU producer. Values from 1 to 8 include the
producer itself. Each producer lazily starts helpers and reuses them across
windows. Nearl divides the available CPUs among active producers, using CPU
affinity where available. CPU quotas and other applications can further
limit the resources available. Reduce the thread count on shared machines.

Workers split the observer and frame pairs within a batch. Each pair preserves
atom order and the original selection and residue expansion rules. Chemistry
callbacks and CUDA dispatch stay on their original threads. More workers can
help host-bound workloads. Measure end-to-end time as well as query time,
especially for small windows or GPU-bound grids.

Density channel batching (experimental)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set both ``NEARL_SHARED_QUERY=1`` and ``NEARL_BATCH_DENSITY=1`` to try
this path in ``Featurizer.run()``. Rebuild the CUDA extension first. Four to
eight built-in DensityFlow channels must share the same coordinates, grid,
cutoff, sigma and aggregation. Mixed samples and custom implementations
use per-feature dispatch. Packed weights and outputs together are limited
to 32 MiB per batch, excluding scratch, queue and allocator overhead.

The consumer uploads coordinates once, runs the existing kernels in stream
order and collects the sample in one transfer. The writer still receives
one grid per channel. This can save time on small grids with many channels.
Benchmark your workload before enabling it, especially on large grids. A single-producer prefetch slot holds a whole
eligible sample when this option is enabled.

.. automodule:: nearl.featurizer
   :members:
   :undoc-members:
   :show-inheritance:
