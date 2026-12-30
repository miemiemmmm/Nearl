Nearl
=====

|pythonver| |license| |rtdlink|


`Nearl <https://github.com/miemiemmmm/Nearl>`_ is a Python framework that converts
molecular structures and molecular dynamics trajectories into 3D feature
grids for machine learning. Nearl can combine static and dynamic
features as channels on the same grid. For example, one channel can map
the distribution of atomic mass in a binding pocket from a single snapshot.
Another can record the fraction of frames in which at least one protein
atom lies within a specified radius of each grid point.

Feature Representations
-----------------------

* **Static features** map properties such as mass onto a grid for one frame.
* **DensityFlow** reduces a series of per-frame grids to a statistic at each point.
* **MarchingObservers** measure local neighborhoods over time. For example,
  mean occupancy gives the fraction of frames in which a site is occupied.

The featurizer can share spatial queries across compatible channels and
schedule CPU preprocessing alongside CUDA work. Write results to HDF5,
consume NumPy batches, or stream CUDA tensors into PyTorch. You can also
register your own Python features and compiled operators.

Getting started
---------------

Browse the documentation on `Read the Docs <https://nearl.readthedocs.io/en/latest/>`_
or the `GitHub Pages mirror <https://miemiemmmm.github.io/Nearl/>`_.

Read the `installation guide <https://nearl.readthedocs.io/en/latest/installation.html>`_
for CPU and CUDA builds. The CPU build supports host processing and
custom CPU features. For an offline CPU example, follow the
`batch PDB tutorial <https://nearl.readthedocs.io/en/latest/tutorial6.html>`_.
The following example requires a CUDA build and GPU.
It downloads the example archive (about 26 MB) on first use with
``wget`` and extracts it with ``tar``. Use a trusted directory because
the loader imports the archive's Python index.

.. code-block:: python

   import os

   import numpy as np

   import nearl
   from nearl.features import DensityFlow
   from nearl.featurizer import Featurizer
   from nearl.io import MemoryWriter, TrajectoryLoader

   data = nearl.get_example_data(os.getenv("NEARL_EXAMPLE_DIR", "nearl_examples"))
   loader = TrajectoryLoader(data["MINI_TRAJSET"], mask="!:T3P")
   params = dict(dimensions=32, spacing=0.5, time_window=10, sigma=1.5, cutoff=3.5)
   writer = MemoryWriter(batch_size=4)
   engine = Featurizer(params, writer=writer)
   engine.register_trajloader(loader)
   engine.register_focus([":LIG"], "mask")
   engine.register_feature(
       DensityFlow(selection=":LIG", weight_type="mass", agg="mean", outkey="mass")
   )
   engine.run()
   grids = writer["mass"]
   assert grids.shape == (10, 32, 32, 32) and np.isfinite(grids).all()
   print(grids.shape)

Each row contains the ligand's mean mass grid for ten frames. The site
is centered on the ligand at the start of each window. The 32 samples
per axis span a 16 Å box at 0.5 Å spacing. For larger trajectories, use
``iter_batches()`` to avoid retaining all rows. See the
`multi-channel walkthrough <https://nearl.readthedocs.io/en/latest/quick_start.html>`_
and `writer guide <https://nearl.readthedocs.io/en/latest/modules_featurizer.html>`_.


Citation
--------

.. begin-citation

If Nearl contributes to your work, please cite the following article:

  Zhang, Y. and Vitalis, A. (2025). Nearl: extracting dynamic features from molecular
  dynamics trajectories for machine learning tasks. *Bioinformatics*, **41**\ (7).
  `doi:10.1093/bioinformatics/btaf321 <https://doi.org/10.1093/bioinformatics/btaf321>`_

.. code-block:: bibtex

  @article{Zhang2025,
    title = {Nearl: extracting dynamic features from molecular dynamics trajectories for machine learning tasks},
    volume = {41},
    ISSN = {1367-4811},
    url = {http://dx.doi.org/10.1093/bioinformatics/btaf321},
    DOI = {10.1093/bioinformatics/btaf321},
    number = {7},
    journal = {Bioinformatics},
    publisher = {Oxford University Press (OUP)},
    author = {Zhang,  Yang and Vitalis,  Andreas},
    editor = {Gao,  Xin},
    year = {2025},
    month = may
  }


.. end-citation

License
-------

This project is licensed under the `MIT LICENSE <https://github.com/miemiemmmm/Nearl/blob/main/LICENSE>`_.



.. |license| image:: https://img.shields.io/badge/License-MIT-yellow.svg
  :target: https://opensource.org/licenses/MIT
  :alt: License

.. |pythonver| image:: https://img.shields.io/badge/python-3.9%2B-blue.svg
  :target: https://www.python.org/downloads/
  :alt: Python 3.9+

.. |rtdlink| image:: https://readthedocs.org/projects/nearl/badge/?version=latest
  :target: https://nearl.readthedocs.io/en/latest/
  :alt: Documentation Status
  