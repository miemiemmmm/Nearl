How a sample reaches the writer
===============================

A sample combines the channels for one trajectory, one time window and
one focus. For example, two trajectories with five complete windows each
and three focus points per window yield 30 samples. Adding four channels
gives four arrays of 30 rows each. It leaves the number of rows unchanged.

.. code-block:: text

   Feature registration + trajectory loader + focus
                          |
              CPU producers (one plan each)
              cache properties, resolve foci
              crop, gather and pack channels
                          |
                    prefetch queue
                          |
                one consumer in plan order
               CPU operators / CUDA dispatch
                          |
                   complete sample
                          |
                  BatchOutputManager
               /          |           \
      HDF5Writer     MemoryWriter     DLPackWriter
          |               |                |
      datasets        NumPy arrays    PyTorch tensors

This diagram shows the batch writer path. Without a writer, Nearl sends
individual results to the existing feature dump hooks. For streaming,
the consumer yields batches directly to the caller. See :doc:`outputs`.

Producers and shared queries
----------------------------

With multiple producers, each worker uses its own feature copies and
processes a subset of trajectories. A producer can prepare the next inputs
while the consumer runs a previous operation. The default
``producer_threads=2`` cannot split a single trajectory across two producers.

Compatible dynamic features can share a crop and coordinate gather for an
explicit focus. The query checks geometry, padding, selection and residue
expansion. Compatible channels reuse the coordinates and choose different
property columns. A custom query can force per-feature queries for the
window. The native worker pool splits observer and frame pairs while
preserving atom order within each pair.

Python controls scheduling and executes custom hooks. Native compute
sections can release the GIL. Python callbacks and Open Babel perception
still require it. A worker must pass per-sample data through the query
result. Reading a producer's mutable cache from the consumer can give
stale data or a missing attribute. See :doc:`tutorial1`.

Ordered execution
-----------------

Consider four compatible DensityFlow channels, a MarchingObservers channel
and another four compatible densities. The planner can dispatch the two
density groups separately, with the observer between them. It never moves
the observer to group all eight densities. A compatible density run has
four to eight adjacent channels with shared coordinates, matching grid,
cutoff, sigma and aggregation, and a packed weights plus output budget of
32 MiB. Longer runs fall back intact.

Query sharing and CUDA batching are separate decisions. For instance, four
float32 outputs of size 128 cubed already use 32 MiB before counting
weights. They can still benefit from shared host queries. See
:ref:`execution-options` for the switches and :doc:`performance` for a
controlled comparison.

Buffer lifetime
---------------

One CUDA consumer owns dispatch. The device context reuses allocations
and pinned staging memory. It can overlap preparation with an outstanding
operation, but must collect that result before another dispatch or context
shutdown. Keep CUDA work out of producer cache and query hooks. Do not
start a second consumer on the shared context. A completed NumPy result
is independent of the next use of the staging buffer. See
:doc:`modules_commands` for low-level lifetime and index limits.
