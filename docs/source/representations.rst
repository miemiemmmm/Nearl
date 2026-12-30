Feature Representations
=======================

A grid can answer several different questions about the same atoms.
For example, choose a ligand as the focus and protein atoms as the selection.

* **Mass** records the distribution of atomic mass in one snapshot. The
  default snapshot is the first frame of the window
  (``frame_offset=0``).
* **DensityFlow** with ``weight_type="mass"`` and ``agg="mean"`` averages the
  mass grids of all frames in the window.
* **MarchingObservers** with ``obs="existence"`` and ``agg="mean"`` gives the
  fraction of frames in which at least one selected atom was within the
  observation radius of each grid point.

The last quantity is dimensionless. A value of 0.8 means that the neighborhood
was occupied in 80% of frames. It does not identify which atom was present.
See :doc:`intro_dynfeat` for the available weights, observables and reductions.

To map an array index back to the trajectory or check a value near the
grid boundary, see :doc:`science`.

To inspect a slice or explore a grid in 3D, see :doc:`intro_visual`.
