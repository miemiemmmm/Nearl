Introduction
============

Nearl turns molecular structures and trajectories into arrays for machine
learning. For example, to study a binding pocket, center a grid on the
ligand and select nearby protein atoms. The ligand sets the location of
the grid even when only protein atoms contribute to its values.

The featurizer reads a trajectory in time windows. Each focus in a window
defines one sample. Each registered feature supplies a channel for that
sample. A mass grid and an occupancy grid can therefore describe the same
pocket at the same locations. See :doc:`representations` for how to
interpret their values.

Choosing a tutorial
-------------------

Follow :doc:`installation` to select a CPU or CUDA build that matches
this documentation. Development builds may report the previous release number.

* **CPU** — :doc:`tutorial6` generates two PDB files locally and verifies
  the positions of two mass peaks in the HDF5 output.
* **CUDA** — :doc:`quick_start` uses an example trajectory to compute eight
  channels over ten time windows. For batch streaming, see :doc:`modules_featurizer`.
* **Model training** — :doc:`tutorial5` uses synthetic grids to test a
  PyTorch training loop on the CPU without trajectory files.
