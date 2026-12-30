Feature customization
=====================

Build a CPU feature that counts receptor–ligand contacts, inspired by
`RF-Score <https://doi.org/10.1093/bioinformatics/btq112>`_. This example
produces a descriptor for each window. Training a scoring model requires
separate affinity labels.

:download:`Download tutorial1_feature_customize.py <_static/tutorial1_feature_customize.py>`
and run ``python tutorial1_feature_customize.py``. The script needs SciPy,
PyTraj, h5py and Nearl with the host extension. It uses the same example
download and ``NEARL_EXAMPLE_DIR`` cache as :doc:`quick_start`.

Count element pairs
-------------------

Each row of a 4 × 9 matrix represents one receptor element and each column
represents one ligand element. For example, the top left entry counts
carbon–carbon pairs within 5.5 Å, including the boundary. Hydrogen atoms
do not contribute. The loader removes T3P water and the example treats every
remaining non-ligand atom as part of the receptor. Adapt this definition for
systems containing other components.

.. literalinclude:: _static/tutorial1_feature_customize.py
   :language: python
   :end-before: class RFScoreFeat

Implement the feature
---------------------

#. In ``cache``, let the base class record atomic numbers and then select the
   ligand and receptor indices once for each trajectory.
#. In ``query``, take the first frame of the window and return coordinates
   and element numbers for both groups. This feature counts pairs directly
   without cropping to a grid. Use coordinates where the interacting groups
   are in the same periodic image.
#. In ``run``, use a SciPy KD-tree to find nearby atoms and count the
   supported pairs. Nearl unpacks the tuple from ``query`` as arguments to
   ``run``. A producer can cache data on a private feature copy, so pass
   trajectory-specific data explicitly.
#. Flatten the counts in row-major order. The inherited ``dump`` method uses
   ``outshape=(None, 36)`` to append one vector to an extensible HDF5 dataset.

.. literalinclude:: _static/tutorial1_feature_customize.py
   :language: python
   :start-at: class RFScoreFeat
   :end-before: if __name__

Run and inspect
---------------

One focus per complete ten-frame window gives ten vectors for the
101-frame sample trajectory. Registering more foci would duplicate each
vector because this implementation ignores ``focal_point``. To inspect
the first sample, restore the 4 × 9 shape after reading it from HDF5.

.. literalinclude:: _static/tutorial1_feature_customize.py
   :language: python
   :start-after: if __name__
   :dedent: 4

For reusable packaged features and optional native operators, see
:doc:`modules_features`.
