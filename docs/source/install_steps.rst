Build Nearl
===========

Start in the repository root with the environment from
:doc:`install_prereq` active. Choose **one** build below. The commands
use the scientific packages already installed in that environment.
Keep ``python``, ``python3`` and ``python3-config`` on the same prefix.

CPU only
--------

When ``nvcc`` is absent from ``PATH``, the build skips ``nearl.all_actions``
and still builds ``nearl.host_actions``. Unload any CUDA module first if
your cluster provides one. Hiding GPU devices alone does not select a CPU build.

.. code-block:: bash

   if command -v nvcc; then
       echo "Remove the CUDA compiler from PATH for a CPU-only build"
   else
       python -m pip install . --no-build-isolation --no-deps
   fi

CUDA
----

The Makefile defaults to ``/usr/local/cuda`` and detects the first GPU's
compute capability with ``nvidia-smi``. If detection fails it defaults to
``sm_80``. For a known target, set the architecture explicitly. This example
targets compute capability 8.6. Adjust the toolkit path and target before
running it.

.. code-block:: bash

   export CUDA_HOME=/usr/local/cuda
   export PATH="$CUDA_HOME/bin:$PATH"
   export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   export CUDA_COMPUTE_CAPABILITY=sm_86
   nvcc --version && python -m pip install . --no-build-isolation --no-deps

Continue to :doc:`install_valid`. If you change toolkits, Python environments
or target architectures, rebuild from a clean checkout.
