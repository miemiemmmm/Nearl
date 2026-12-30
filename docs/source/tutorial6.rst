Batch single-frame PDB files into HDF5
======================================

Treat each single-frame PDB as a trajectory with ``time_window=1``. Give
``TrajectoryLoader`` one tuple per file. The trailing comma in
``(str(path),)`` makes it a one-element tuple. Each structure here has one
ligand focus and produces one row per channel.

Choose the grid calculation
---------------------------

The downloadable example writes two tiny PDB files and an HDF5 file in a
temporary directory. Run it from the download directory with Nearl installed.

.. code-block:: console

   $ python static_pdb_featurization.py

The default CPU example uses Nearl's compiled host extension for the spatial
query. A custom ``BinnedMass`` then assigns the entire mass of each atom to
one grid bin. For the built-in Gaussian ``Mass`` feature, use a CUDA build
and a visible GPU.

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
peaks at ``(4, 4, 4)`` in both structures. The alanine carbon lies 2 Å to
either side of the ligand and peaks at x indices 2 and 6. One producer keeps
these rows in loader order. The CPU check also verifies the mass of one
carbon per channel per structure.

To keep the results, set ``output`` to a new path outside the temporary
directory. The HDF5 writer appends to compatible existing datasets.
Replace the generated paths with your own files and check both the focus
mask and the feature selections against their residue names. For a training
example using the same channel layout, see :doc:`tutorial5`.
