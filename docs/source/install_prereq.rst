Prepare a Linux environment
===========================

Install Git, GNU Make and a C++17 compiler (``g++``). Use a fresh checkout
so that a previous build cannot supply stale shared libraries. For the
downloadable data examples, install ``wget`` and ``tar``.

The following environment follows the CPU test job and uses Python 3.12.
AmberTools supplies PyTraj. Check that the import works before building
Nearl. Use a shell initialized for micromamba.

.. code-block:: bash

   git clone https://github.com/miemiemmmm/Nearl.git
   cd Nearl
   micromamba create -n nearl -c conda-forge python=3.12 pip setuptools wheel \
       pybind11 ambertools numpy scipy h5py pytorch-cpu rdkit openbabel \
       scikit-learn joblib
   micromamba activate nearl
   python -c "import pytraj, torch, rdkit, openbabel; print(pytraj.__version__)"
   python3-config --includes

For PyTorch CUDA tensors, substitute ``pytorch-gpu`` for ``pytorch-cpu``
when creating the environment. This choice controls PyTorch. Compiling
Nearl's CUDA extension also requires the CUDA toolkit with ``nvcc``, headers
and the CUDA runtime library. Use a toolkit compatible with the target GPU,
driver and host compiler.

Optional components
-------------------

* The native chemistry extension needs matching Open Babel development
  headers. See :ref:`native-chemistry`.
* :doc:`intro_visual` describes the optional SiESTA-Surf and Open3D viewers.
  Notebook trajectory viewing uses NGLView.
* For charges, check whether your topology supplies them before choosing
  an external calculator such as ChargeFW2.

Continue to :doc:`install_steps`.
