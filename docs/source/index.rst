Nearl
=====

.. include:: ../../README.rst
   :start-after: |pythonver| |license| |rtdlink|
   :end-before: Feature Representations

Choose a first run
------------------

Begin with :doc:`installation`. Use the source revision that matches
these pages. Development builds may report the previous release number.

* **CPU, no downloads** — :doc:`tutorial6` creates two PDB structures
  and checks the positions of two mass peaks in HDF5.
* **CUDA, example trajectory** — :doc:`quick_start` builds eight channels
  and checks the output of ten time windows. See :doc:`modules_featurizer`
  to stream batches instead of writing a file.
* **Training** — :doc:`tutorial5` uses synthetic grids to check a PyTorch
  training loop on the CPU. No trajectory files are required.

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
