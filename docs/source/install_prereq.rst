Prepare a Linux environment
===========================

Install Git, GNU Make and a C++17 compiler (``g++``). Use a fresh checkout
so that a previous build cannot supply stale shared libraries. For the
downloadable data examples, install ``wget`` and ``tar``.

The following environment follows the CPU test job and uses Python 3.12.
AmberTools supplies PyTraj. Check that the import works before building
Nearl. Use a shell initialized for
`micromamba <https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html>`_.
Clone the repository once and record the revision for reproducibility.
For a release, check out its matching tag before installation.

.. code-block:: bash

   git clone https://github.com/miemiemmmm/Nearl.git
   cd Nearl
   git rev-parse HEAD

CPU environment
---------------

.. code-block:: bash

   micromamba create -n nearl -c conda-forge python=3.12 pip setuptools wheel \
       pybind11 ambertools numpy scipy h5py pytorch-cpu rdkit openbabel \
       scikit-learn joblib
   micromamba activate nearl
   python -c "import pytraj, torch, rdkit, openbabel; print(pytraj.__version__)"
   python3-config --includes

CUDA environment
----------------

For PyTorch CUDA tensors, use this environment instead of the CPU one.

.. code-block:: bash

   micromamba create -n nearl-gpu -c conda-forge python=3.12 pip setuptools wheel \
       pybind11 ambertools numpy scipy h5py pytorch-gpu rdkit openbabel \
       scikit-learn joblib
   micromamba activate nearl-gpu
   python -c "import pytraj, torch, rdkit, openbabel; print(pytraj.__version__)"
   python3-config --includes

PyTorch and Nearl are built separately. Compiling Nearl's CUDA extension
requires the CUDA toolkit with ``nvcc``, headers and the CUDA runtime.
Use your cluster's toolkit module or follow the
`NVIDIA Linux installation guide <https://docs.nvidia.com/cuda/cuda-installation-guide-linux/>`_
for the driver and host compiler requirements of your toolkit.
Nearl CI checks compilation with CUDA 12.6 and 13.2.

Optional components
-------------------

* The native chemistry extension needs matching Open Babel development
  headers. See :ref:`native-chemistry`.
* :doc:`intro_visual` describes the optional SiESTA-Surf and Open3D viewers.
  Notebook trajectory viewing uses NGLView.
* For charges, check whether your topology supplies them before choosing
  an external calculator such as ChargeFW2.

Continue to :doc:`install_steps`.
