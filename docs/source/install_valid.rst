Verify the installed package
============================

Run these checks outside the repository. Isolated mode ignores the working
directory and ``PYTHONPATH``, so a local build cannot mask an incomplete
installation in the active environment.

.. code-block:: bash

   cd ~
   python -I -c "import pytraj, nearl; from nearl import host_actions, features, featurizer; print(nearl.__version__, host_actions.__file__)"

A CPU build can print ``Could not import all_actions submodule`` during
import. This is expected when you intentionally skipped CUDA. Check that
the host extension path still prints.

For a **CPU-only build**, skip the remaining CUDA checks and try
:doc:`tutorial6` for a first CPU grid. The CUDA validator expects the compiled
``all_actions`` module even on a machine without a visible GPU.

For a **CUDA build**, activate the same environment and reload the toolkit
module or runtime library path in each new shell. On a login node, verify the imports, exported symbols
and embedded architectures. Device checks can be skipped.

.. code-block:: bash

   python -I -m nearl.valid_installation

On the target GPU node require the runtime checks as well. These check
device compatibility and run a small voxelization. If you plan to use
DLPackWriter, verify PyTorch independently.

.. code-block:: bash

   python -I -m nearl.valid_installation --require-gpu
   python -I -c "import torch; print(torch.ones(1, device='cuda'))"

Continue to :doc:`quick_start` once the GPU checks pass.
See :doc:`troubleshooting` if a check fails.
