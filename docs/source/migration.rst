Upgrade from 0.1.0
==================

Keep the original environment, input files and output datasets until you
have checked a representative trajectory with the new build. Record the
topology, frame range, selections, focus points, feature order, grid settings
and charge source. Follow :doc:`installation` in a fresh environment.

Which results need regenerating?
--------------------------------

* **Non-cubic voxel and observer grids** now follow NumPy axis order
  ``(x, y, z)``. Regenerate cached grids from coordinates. A reshape alone
  cannot recover the corrected sampling. Recheck downstream crops, labels
  and model inputs before mixing datasets.
* **Cubic indexing** is unchanged. Check results that relied on CPU
  sampling, clipping near a boundary, strict cutoff comparisons or native
  automatic translation. Native auto-translation centers on the sampled
  lattice and leaves input coordinates unchanged.
* **Windows longer than 512 frames** need a fresh calculation even for
  cubic grids. In 0.1.0, DensityFlow and MarchingObservers could reduce
  only the first 512 frames of each such window. The new implementation
  uses the complete window up to the 65,535-frame limit, subject to
  memory and index limits. A 1,000-frame mean can therefore change.
* Check grid dimensions, weights, kernel parameters and observable and
  aggregation IDs before running a large job. Unsupported IDs now raise
  ``ValueError``. See :doc:`modules_commands` for range limits.

Preserve a reference run
------------------------

Keep imports from ``nearl.features`` and the existing ``outfile`` and
``Feature.dump`` workflow for the first comparison. Use a **new output
path** for each run. Appending new rows to old datasets can conceal
differences. On the new build, set ``producer_threads=1`` in the featurizer
configuration for comparisons using ``outfile``. Multiple producers can
change row order. Neither the legacy grid datasets nor HDF5Writer record
the sample identifiers automatically.

For parallel comparisons, use ``MemoryWriter`` and ``iter_batches()`` on the
new build. Match rows by ``trajectory_ids``, ``frame_indices`` and
``observer_indices`` against a known reference order. Keep the loader
and focus lists identical. If the order of an old dataset is unknown,
regenerate the reference before making row-level comparisons.

To isolate changes in execution, run a second comparison on the new
build with the following environment settings.

.. code-block:: bash

   export NEARL_SHARED_QUERY=0
   export NEARL_BATCH_DENSITY=0
   export NEARL_NATIVE_CHEM=0
   export NEARL_QUERY_THREADS=1

These disable optional acceleration. The corrected grid definitions still
apply. Compare output keys, row counts, shapes and finite values before
checking numerical differences. Include a boundary case and an empty
selection. Restore automatic execution in a fresh shell once validated.

Adopt new interfaces separately
-------------------------------

* Existing feature subclasses keep their ordinary hooks. Register plugins
  only when you need reusable names or operators. See :doc:`modules_features`.
* Pass a batch writer separately to the featurizer and omit ``outfile``.
  Check custom dump behavior and output types in :doc:`modules_featurizer`
  before switching. Test a small batch first, especially for device output.
