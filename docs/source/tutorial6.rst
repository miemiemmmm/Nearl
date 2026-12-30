Batch single-frame PDB files into HDF5
======================================

Treat each single-frame PDB as a trajectory with ``time_window=1``. Give
``TrajectoryLoader`` one tuple per file. The trailing comma in
``(str(path),)`` makes it a one-element tuple. Each structure here has one
ligand focus and produces one row per channel.

Choose the grid calculation
---------------------------

The downloadable example writes two small PDB files and an HDF5 file in a
temporary directory. Run it from the download directory with Nearl installed.

.. code-block:: console

   $ python static_pdb_featurization.py

The default CPU example uses Nearl's compiled host extension for the spatial
query. A custom ``BinnedMass`` then assigns the entire mass of each atom to
the nearest grid sample. Nearl supplies positions relative to sample zero.
The half-spacing shift places bin edges halfway between samples. If two samples are
equally close, ``BinnedMass`` selects the higher index. For the built-in
Gaussian ``Mass`` feature, use a CUDA build and a visible GPU.

.. code-block:: console

   $ python static_pdb_featurization.py --cuda

The two calculations have different spatial distributions. Use the same
choice during training and inference.

.. literalinclude:: _static/static_pdb_featurization.py
   :language: python

:download:`Download the batch PDB example <_static/static_pdb_featurization.py>`

Inspect the output
------------------

Each dataset has shape ``(2, 9, 9, 9)``. With 1 Å spacing the central ligand
peaks at ``(4, 4, 4)`` in both structures. The alanine carbon lies 2.1 Å to
either side of the ligand and peaks at x indices 2 and 6. One producer keeps
these rows in loader order. The CPU check also verifies the mass of one
carbon per channel per structure.

Keep the grids and train on them
---------------------------------

.. code-block:: bash

   python static_pdb_featurization.py --output sites.h5
   python tutorial5_train.py --features sites.h5

Download the second script from :doc:`tutorial5`. Use a new path each
time. The output option saves both grids, the structure names and the
known left/right labels. One producer and one site per file keep the
two input rows in order. With multiple producers, capture sample IDs
from the batch metadata before joining external labels.

For your own structures, replace the generated paths, masks, expected
peaks and labels. Keep the actual input order and verify each structure's
residue names. The fixed labels apply only to these two example structures.
