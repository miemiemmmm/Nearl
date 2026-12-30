Nearl
=====

.. include:: ../../README.rst
   :start-after: |pythonver| |license| |rtdlink|
   :end-before: Feature Representations

Example workflows
-----------------

Follow the :doc:`installation` guide for the source revision used in
this documentation. Development builds may report the previous release number.

* **CPU (locally generated data)** — :doc:`tutorial6` creates two PDB files
  and verifies the positions of two mass peaks in the HDF5 output.
* **CUDA (example trajectory)** — :doc:`quick_start` computes eight channels
  and checks the output for ten time windows. See :doc:`modules_featurizer`
  for instructions on streaming batches instead of writing a file.
* **Training (synthetic grids)** — :doc:`tutorial5` tests a PyTorch training
  loop on the CPU without trajectory files.

.. toctree::
   :maxdepth: 2
   :caption: Get started

   installation
   quick_start
   intro_visual
   intro_dynfeat

.. toctree::
   :maxdepth: 1
   :caption: Tutorials

   tutorial1
   tutorial2
   tutorial3
   tutorial4
   tutorial5
   tutorial6


.. toctree::
   :maxdepth: 0
   :caption: API Reference
   
   modules_features
   modules_featurizer
   modules_traj
   modules_trajloader
   modules_commands
   modules_nearl


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

.. include:: ../../README.rst
   :start-after: .. begin-citation
   :end-before: .. end-citation
