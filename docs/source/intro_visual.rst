:orphan:

Feature Visualization
=====================

Run :doc:`quick_start` first and set ``FEATURES`` to the HDF5 path printed
by the script. The following commands inspect row zero of the protein
mass fluctuation channel.

Inspect a slice without a display
---------------------------------

.. code-block:: bash

   export FEATURES=/path/to/features.h5
   python -m pip install matplotlib

Run the following Python code in the same environment. The PNG shows a
slice through the box with x horizontal and y vertical. Brighter regions
have greater variation in voxelized protein mass over the window.

.. code-block:: python

   import os
   import h5py
   import matplotlib.pyplot as plt

   with h5py.File(os.environ["FEATURES"], "r") as grids:
       plane = grids["df_mass_std_prot"][0, :, :, 16]
   plt.imsave("slice.png", plane.T, origin="lower", cmap="viridis")

For the saved CPU example from :doc:`tutorial6`, set ``FEATURES=sites.h5``
and use ``grids["alanine"][0, :, :, 4]``. Its peak is left of center.

Interactive viewers
-------------------

Both commands require a graphical session with the optional
`SiESTA-Surf <https://github.com/miemiemmmm/SiESTA>`_ and
`Open3D <https://www.open3d.org/>`_ packages installed. Use the
Quick Start file for both commands.

.. code-block:: bash

   export FEATURES=/path/to/features.h5
   nearl-view-slice -f "$FEATURES" -i 0 -t df_mass_std_prot -z 4 -b 0 -c jet

Use ``nearl-view-slice --help`` to select other planes and color maps.
With zero-based indices, plane 4 is the fifth z sample.

.. image:: _static/visual_demo1.png
  :width: 800
  :align: center



Inspect a volume
----------------

Use the same file and channel to compare the slice against a 3D view.
Adjust the percentile threshold with ``-p`` to reveal lower values.

.. code-block:: bash

   nearl-view-voxel -f "$FEATURES" -i 0 -t df_mass_std_prot -p 95
   nearl-view-voxel --help

.. image:: _static/visual_demo2.png
  :width: 800
  :align: center

