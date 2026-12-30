Visualize the features
======================

Run :doc:`quick_start` first and set ``FEATURES`` to the HDF5 path printed
by the script. The following commands inspect row zero of the protein
mass fluctuation channel. Use a graphical session with the optional
SiESTA-Surf and Open3D packages installed.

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

