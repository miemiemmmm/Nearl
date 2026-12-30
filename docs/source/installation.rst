Installation
============

Choose a Linux build for the work you intend to run. Both paths use the
same Python package and compile the C++ host extension.

* **CPU only** supports trajectory handling, host queries, CPU features
  and custom operators. Use this path for development without a CUDA toolkit.
* **CUDA** adds the built-in voxelization, density flow, marching observer
  and aggregation kernels. A GPU is needed to run them. You can compile
  on a login node if you specify the target architecture.

.. toctree::
   :maxdepth: 1

   install_prereq
   install_steps
   install_valid

Before reusing cached grids, check the :doc:`changelog` for changes to
non-cubic grids and long time windows.
