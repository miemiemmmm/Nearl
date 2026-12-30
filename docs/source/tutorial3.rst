Choose a moving or fixed focus
==============================

A focus places the center of a feature grid. A feature's ``selection`` decides
which atoms contribute to it. For example, you can follow a ligand with
``register_focus([":LIG"], "mask")`` while computing a grid of nearby protein
atoms. A mask matching several residues gives one center for their combined
atoms. Supply separate masks to request separate centers.

Choose a representation
-----------------------

* **mask** takes a list of Amber masks. Nearl resolves them against each
  topology. Check that each mask matches atoms in every input.
* **index** takes a list of groups of zero-based atom indices. Use it when
  atom ordering is consistent across trajectories. For different orderings,
  see :doc:`tutorial4`.
* **absolute** takes a NumPy array of shape ``(centers, 3)`` in the input
  coordinate system, in angstroms. A fixed grid is useful when all structures
  have already been aligned to the same reference.

For mask and index groups, Nearl computes the unweighted mean position of the
selected atoms in the **first frame of each complete window**. Make the
selected structure whole before taking this mean if it crosses a periodic
boundary.

Inspect the centers on the CPU
------------------------------

The example constructs four frames in memory from a tiny PDB. With a window of
two frames, the centers come from frames 0 and 2. The moving ligand starts at
x = 1 Å and reaches x = 3 Å at the second window. The absolute case requests
both positions in each window.

Run ``python tutorial3_focus.py`` after downloading the script below.

.. literalinclude:: _static/tutorial3_focus.py
   :language: python

:download:`Download the focus example <_static/tutorial3_focus.py>`

``FOCALPOINTS`` has shape ``(windows, centers, 3)``. The moving example
produces ``(2, 1, 3)`` and the fixed example produces ``(2, 2, 3)``.
Registering a new focus replaces the previous definition. During a normal
``run()``, register the loader and the desired focus once. The engine sets
the current trajectory and parses its centers automatically.
