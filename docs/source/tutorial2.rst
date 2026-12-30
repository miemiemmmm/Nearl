Load custom trajectories
========================

Combine a topology file with coordinates from HDF5. The example uses
the layout of the `MISATO dataset <https://doi.org/10.1038/s43588-024-00627-2>`_.
If your files already follow that layout, Nearl also provides
``nearl.io.MisatoTraj``. This example shows how to write an adapter for
different dataset names, topology paths or identity schemes.

:download:`Download tutorial2_customize_traj.py <_static/tutorial2_customize_traj.py>`.
Run ``python tutorial2_customize_traj.py`` with PyTraj, h5py and Nearl
installed. The default check works offline on CPU.

Build a trajectory
------------------

:class:`~nearl.io.traj.Trajectory` wraps a PyTraj trajectory with a topology
(``top``), coordinates in Å (``xyz``, shaped frames × atoms × 3) and an
``identity`` used to match metadata. Each tuple supplied to
:class:`~nearl.io.trajloader.TrajectoryLoader` becomes positional arguments
to the adapter. The loader passes options as keyword arguments.

The adapter removes water and ions omitted from the coordinate file.
Apply this step only if it matches your data. A shape check catches missing
atoms, but reordered atoms require checking atom names and indices against
the source topology. The optional stride takes precedence over explicit
frame indices. Use increasing, unique indices for HDF5 reads.
When requested, alignment uses protein alpha carbons before the mask
filters both the topology and coordinates.

.. literalinclude:: _static/tutorial2_customize_traj.py
   :language: python
   :end-before: def check_loader

Check the adapter offline
-------------------------

Create a two-atom topology and four frames. The ``:MOL`` mask retains
only the second atom. A stride of two selects frames 0 and 2, so the expected
x coordinates are 3 and 5 Å. The check prints ``demo (2, 1, 3)``.

.. literalinclude:: _static/tutorial2_customize_traj.py
   :language: python
   :start-at: def check_loader
   :end-before: def load_misato

Load MISATO trajectories
------------------------

For the optional `MISATO download <https://zenodo.org/records/7711953>`_,
supply the directory containing both ``MD.hdf5`` and
``parameter_restart_files_MD``. For example, the code ``10gs`` maps to
``parameter_restart_files_MD/10gs/production.top.gz`` and the HDF5
dataset ``/10GS/trajectory_coordinates``. Use codes present in your copy.

.. literalinclude:: _static/tutorial2_customize_traj.py
   :language: python
   :start-at: def load_misato
   :end-before: def voxelize

.. code-block:: bash

   python tutorial2_customize_traj.py --misato /path/to/misato 10gs

Featurize a trajectory
----------------------

With CUDA available, add ``--voxelize`` to the command above. Check first
that the ligand is named ``MOL`` and that each trajectory has at least ten
frames. The script writes the mass of the surrounding atoms on a ligand-centered
grid for the first frame in each complete ten-frame window.

.. literalinclude:: _static/tutorial2_customize_traj.py
   :language: python
   :start-at: def voxelize
   :end-before: if __name__
