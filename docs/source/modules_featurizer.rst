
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

.. automodule:: nearl.featurizer
   :members:
   :undoc-members:
   :show-inheritance:
