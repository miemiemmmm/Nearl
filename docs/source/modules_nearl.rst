.. _module_nearl:

Package utilities
-----------------

.. autofunction:: nearl.get_example_data

Historical experiment inputs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The `v0.1.0 data directory <https://github.com/miemiemmmm/Nearl/tree/v0.1.0/data>`_
preserves the original CASF 2016 test list, MISATO training and test lists
and PDBBind 2020 tables. Preserve row order and repeated identifiers when
reproducing a historical split. The `original scripts <https://github.com/miemiemmmm/Nearl/tree/v0.1.0/scripts>`_
include site-specific paths and rely on external datasets. For the last
revision of the Slurm benchmark job, see the
`pre-cleanup scripts <https://github.com/miemiemmmm/Nearl/tree/51e1159a07f79f5ec0cd72b0d02464d1ca06f5fe/scripts>`_.

To inspect the historical inputs in a separate directory, run the following
from a checkout containing the release tag. Choose a new destination.

.. code-block:: bash

   git archive --output=../nearl-experiments.tar v0.1.0 data scripts

Current indexed benchmarks accept one identifier per line with ``--trajlist``,
a MISATO directory with ``--database_dir`` and a user-provided CSV with
``--baseline_map``. The affinity feature needs pandas and columns named
``pdbcode`` and ``pK``. Use lower-case identifiers matching the loaded
trajectories. With ``--trajlist_format paired``, each line instead contains a
trajectory path followed by its topology path. No affinity table is read.
