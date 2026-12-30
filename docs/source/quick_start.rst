.. _ref_quick_start:

Start your first featurization
==============================

Build eight channels around a ligand and inspect their HDF5 datasets.
This example needs a CUDA build, a visible GPU and Open Babel for aromaticity.
For a first CPU grid try :doc:`tutorial6`. For a CPU contact vector see
:doc:`tutorial1`. For an offline loader see :doc:`tutorial2`.

:download:`Download quick_start.py <_static/quick_start.py>` and run it with
``python quick_start.py``. The first run uses ``wget`` and ``tar`` to retrieve
the example archive (about 26 MB). The script reads the archive's Python
index. Use a trusted directory and dataset. The default cache is
``./nearl_examples``. Set ``NEARL_EXAMPLE_DIR`` to reuse an existing cache.

.. _ref_quick_start_trajloader:

Load trajectories
-----------------

:class:`~nearl.io.trajloader.TrajectoryLoader` accepts a sequence of argument
tuples. Each pair in ``MINI_TRAJSET`` supplies a NetCDF trajectory and its
matching PDB topology to :class:`~nearl.io.traj.Trajectory`. The loader
opens each trajectory when needed. The mask removes the T3P water residues
before any feature sees the coordinates.

.. literalinclude:: _static/quick_start.py
   :language: python
   :end-before: if __name__

.. literalinclude:: _static/quick_start.py
   :language: python
   :start-after: if __name__
   :end-before: # Initialize the featurizer
   :dedent: 4

In a notebook with NGLView installed, inspect a trajectory with
``nearl.io.Trajectory(*EXAMPLE_DATA["MINI_TRAJSET"][0]).visualize()``.
For other formats, check the
`CPPTRAJ format guide <https://amberhub.chpc.utah.edu/cpptraj/trajectory-file-commands/>`_.

.. _ref_quick_start_featurizer:

Initialize a featurizer
-----------------------

A 16 Å box sampled at 32 points per axis gives 0.5 Å spacing.
The :class:`~nearl.featurizer.Featurizer` divides the trajectory into
non-overlapping windows of ten frames. Each run creates a fresh directory
to avoid appending duplicate rows to an existing HDF5 file.

.. literalinclude:: _static/quick_start.py
   :language: python
   :start-after: # Initialize the featurizer
   :end-before: # Use a simple list
   :dedent: 4

.. _ref_quick_start_features:

Register features
-----------------

Each channel needs its own ``outkey``, which becomes the HDF5 dataset name.
For this system, ``:LIG`` selects the ligand and ``!(:LIG,T3P)`` selects
its surroundings. Check residue names and other components such as ions
before reusing these masks on a different system.

Register a list of aromaticity features, then add mass features one at a
time. These static channels use the first frame of each window by default.

.. literalinclude:: _static/quick_start.py
   :language: python
   :start-after: # Use a simple list
   :end-before: # Use a dictionary
   :dedent: 4

A dictionary keeps related dynamic features together. Nearl registers its
values in insertion order. Each feature still supplies its own ``outkey``.
The observers measure mean local mass density and the density flows measure
how much the voxelized mass varies across frames. See :doc:`intro_dynfeat`.

.. literalinclude:: _static/quick_start.py
   :language: python
   :start-after: # Use a dictionary
   :end-before: # Register the trajectory loader
   :dedent: 4

.. _ref_quick_start_featurization:

Start featurization
-------------------

For each window, the center of geometry of the ligand in its first frame
defines the focus for all eight channels. This keeps the grids aligned.
The feature masks still determine which atoms contribute.

.. literalinclude:: _static/quick_start.py
   :language: python
   :start-after: # Register the trajectory loader
   :end-before: # Inspect the output
   :dedent: 4

.. _ref_quick_start_viewoutput:

Check the output
----------------

The example trajectory has 101 frames. With one focus and ten complete
windows, every dataset has shape ``(10, 32, 32, 32)``. The warning about
the last unused frame is expected. The axes are sample, x, y and z.

.. literalinclude:: _static/quick_start.py
   :language: python
   :start-after: # Inspect the output
   :dedent: 4

Use the printed file path in :doc:`intro_visual`. Move the output out of
the temporary directory before keeping it for training.

Use your own files
------------------

For an ordinary trajectory and matching topology, replace the example
loader. Supply the coordinate file first. Check that atom order agrees
between files and that the ligand is whole under periodic imaging.

.. code-block:: python

   from nearl.io import TrajectoryLoader

   loader = TrajectoryLoader([("traj.nc", "top.pdb")], mask="!:T3P")
   traj = loader[0]
   print(traj.n_frames, sorted({r.name for r in traj.top.residues}))
   ligand = traj.top.select(":LIG")
   assert len(ligand) > 0 and traj.n_frames >= 10

Adapt the `Amber masks <https://amberhub.chpc.utah.edu/atom-mask-selection-syntax/>`_
in the loader, focus and channels together. Replace the expected ten
rows with the number of complete windows times the number of centers,
summed over trajectories. The aromaticity comparison is specific to the
example ligand and pocket. Use :doc:`tutorial2` for custom file formats.

This walkthrough uses ``outfile`` so the visualization tools can read
the grid parameters. For new aligned datasets, see ``HDF5Writer`` in
:doc:`modules_featurizer`.
