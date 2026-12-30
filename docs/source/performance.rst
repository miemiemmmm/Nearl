Measure and tune a workload
===========================

Start with a representative trajectory and record the topology, frame
window, selections, focus count, grid dimensions, feature order, output
destination and hardware. Keep them fixed when comparing execution settings.
Check output shapes and numerical agreement before interpreting timings.

Separate query time from application time
-----------------------------------------

Run from the checkout with local extensions built. The first command uses
synthetic inputs and the host extension. The second requires a GPU. Each
JSON path must be new.

.. code-block:: bash

   export PYTHONPATH="$PWD"
   python benchmarks/multichannel.py --channels 8 --dims 32 --sites 4 \
       --float64 --repeats 3 --output host.json
   python benchmarks/multichannel.py --channels 8 --dims 32 --sites 4 \
       --float64 --pipeline --repeats 3 --output pipeline.json

The host probe reports ``cold_cache_s``, ``warm_cache_s`` and ``query_s``.
The pipeline probe reports ``pipeline_s`` including loading, configuration,
featurization, finite checks and uncompressed HDF5 output. Readback follows
timing. Both discard a warm-up and report medians and median absolute
deviations. The OS file cache is not cleared. Compare throughput within
the same mode. A host improvement can disappear behind GPU work or I/O.

For a real trajectory prepared for this benchmark, add ``--dusk DIRECTORY``.
The directory must contain ``top.prmtop``, ``target.npz`` with ``xyz`` and
``static.npz`` with ``ca`` and ``idx``. Repeat with your production writer
and data layout before extrapolating. Use ``--mixed`` to replace the last
density with an observer.

Change one setting at a time
----------------------------

* **Host queries dominate.** Compare ``NEARL_QUERY_THREADS=1`` with
  ``auto`` and then explicit limits such as 2 and 4. For fixed work,
  efficiency at N threads is the one-thread time divided by N times the
  N-thread time. Keep producer count and CPU affinity fixed. More
  producers help only when there are enough independent trajectories.
* **Transfers dominate.** Compare automatic execution with
  ``NEARL_BATCH_DENSITY=0``. Disabling ``NEARL_SHARED_QUERY`` also
  disables density batching. Keep batching disabled on both runs when
  measuring query sharing alone. See :doc:`execution` for eligibility.
* **Output dominates.** Compare writers on the same input. Try a smaller
  batch when memory is tight. Increasing ``writer_capacity`` lets the
  producer get further ahead but increases resident memory. Track peak
  host and device memory separately.

.. code-block:: bash

   python benchmarks/output.py --dims 32 --sites 4 --repeats 3 --torch

The last command needs CUDA-enabled PyTorch. Omit ``--torch`` for the
other writers. The underlying featurization still uses CUDA.

Inspect overlap
---------------

Install the optional Python ``nvtx`` package and make Nsight Systems
available on the GPU node. Enable ranges before importing Nearl. Use a
fresh report name and run separately from throughput measurements.

.. code-block:: bash

   NEARL_NVTX=1 nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
       -o channels python benchmarks/multichannel.py --dims 32 --sites 4 \
       --pipeline --float64 --repeats 1
   nsys stats --report nvtx_pushpop_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum channels.nsys-rep

Inspect the timeline for gaps between kernels. Compare consumer waits
with producer cache and query ranges. Compare kernel duration with
host-to-device and device-to-host copies. The trace includes warm-up.
Nested ranges and concurrent threads overlap, so adding their durations
can exceed wall time.
