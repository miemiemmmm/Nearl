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

Follow :doc:`installation` to choose a CPU or CUDA build. The CUDA
:doc:`quick_start` walks through loading a trajectory, registering
features and checking the resulting HDF5 datasets.
