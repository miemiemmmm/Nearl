.. _ref_dynamic_features:

Dynamic Features
================

A static feature such as :class:`Mass <nearl.features.Mass>` or
:class:`Aromaticity <nearl.features.Aromaticity>` voxelizes one frame.
A **dynamic feature** describes a *window* of consecutive frames. It
transcribes every frame onto the grid and then collapses the time axis,
so the result has the same shape as a static feature but carries
information about motion.

Nearl provides two ways to construct the field for a single frame.

- :class:`DensityFlow <nearl.features.DensityFlow>` spreads each atom onto the grid as a
  Gaussian, so a frame becomes a density field.
- :class:`MarchingObservers <nearl.features.MarchingObservers>` turns every grid point into
  an observer that reports one measurement about the atoms around it.


The two stages
--------------

Both features use two stages.

1. **Transcription.** Every frame of the slice becomes a ``[X,Y,Z]`` grid, so a slice of
   ``F`` frames becomes an ``[F,X,Y,Z]`` tensor.
2. **Aggregation.** At each grid point the ``F`` values form a short time series, which the
   ``agg`` function reduces to a single number. The tensor collapses back to ``[X,Y,Z]``.

Because the output shape is unchanged, dynamic and static features can be stacked as
channels of the same 3D grid.

The slice length ``F`` is the featurizer's ``time_window``.

.. literalinclude:: _static/dynamic_features.py
   :language: python
   :start-at: FEATURIZER_PARMS =
   :end-before: LIGAND =

Each trajectory gives ``n_frames // time_window`` non-overlapping slices.
Each complete slice produces one entry per focus for every feature.
A 101-frame trajectory with ``time_window=10`` yields 10 slices and
ignores the last frame, which the featurizer reports as a warning.

.. tip::

  Built-in channels normally cache weights once per trajectory. Geometry-dependent
  properties such as aromaticity are perceived from the first frame. The resulting
  field tracks the motion of atoms with fixed weights across the window.

Anatomy of a dynamic feature
----------------------------

Both features accept the following core arguments.

.. list-table::
  :header-rows: 1
  :widths: 18 82

  * - Argument
    - Meaning
  * - ``selection``
    - Which atoms contribute, as an Amber-style mask (e.g. ``":LIG"``). With ``byres=True``,
      Nearl expands the selected atoms in the padded box to their whole residues.
  * - ``weight_type``
    - The per-atom number being transcribed. See `Choosing the weight`_.
  * - ``agg``
    - How the ``F`` per-frame values collapse into one. See `Choosing the aggregation`_.
  * - ``cutoff``
    - For ``DensityFlow``, the radius beyond which an atom stops contributing to a grid point.
      For ``MarchingObservers``, the radius each observer can see.
  * - ``sigma``
    - Width of the Gaussian used by ``DensityFlow``. ``MarchingObservers`` does not use it.
  * - ``obs``
    - ``MarchingObservers`` only. Sets what each observer measures. See `Marching observers`_.
  * - ``outkey``
    - Name of the dataset written into the featurizer's HDF5 output file.

Arguments left unset are inherited from the featurizer when the feature is registered, so
``cutoff``, ``sigma``, ``dimensions``, ``lengths`` and ``outfile`` normally only need to be
given once in ``FEATURIZER_PARMS``.

.. note::

  ``selection`` decides *which atoms* are transcribed. :meth:`register_focus
  <nearl.featurizer.Featurizer.register_focus>` decides *where the box sits*. Selecting the
  pocket while focusing on the ligand is a common and deliberate combination.


Property density flow
---------------------

.. image:: _static/pdf_scheme.png
  :width: 800
  :align: center

Each selected atom spreads its weight over grid points strictly inside
``cutoff`` using a Gaussian of width ``sigma``. Nearl normalizes the
weights over the sampled neighborhood before clipping it to the grid.
An atom near the boundary can therefore deposit only part of its weight. Stacking the frames gives a
density field that evolves over the window, and the aggregation asks one question of the
short time series sitting at each grid point.

.. code-block:: python

  import nearl.features

  # Where the ligand's mass sits on average over the window
  nearl.features.DensityFlow(
    selection=":LIG", weight_type="mass", agg="mean", outkey="df_mass_mean"
  )

  # Where that density fluctuates the most: the mobile part of the ligand
  nearl.features.DensityFlow(
    selection=":LIG", weight_type="mass", agg="standard_deviation", outkey="df_mass_std"
  )

  # Where aromatic pocket atoms are systematically moving in or out
  nearl.features.DensityFlow(
    selection="!(:LIG,T3P)", weight_type="aromaticity", agg="drift", outkey="df_arom_drift"
  )


Marching observers
------------------

.. image:: _static/marching_observers_scheme.png
  :width: 800
  :align: center

Each grid point is a fixed observer with a viewing radius of ``cutoff``
that includes atoms exactly on the boundary. In each frame it looks at the selected atoms inside that radius
and reports a single number, chosen with ``obs``. The ``F`` reports are then aggregated like
any other dynamic feature.

.. code-block:: python

  # How crowded each observer is, averaged over the window
  nearl.features.MarchingObservers(
    selection=":LIG", obs="density", weight_type="mass", agg="mean", outkey="obs_density_mean"
  )

  # The largest number of distinct ligand atoms seen in a single frame
  nearl.features.MarchingObservers(
    selection=":LIG", obs="distinct_count", weight_type="atomic_id", agg="max",
    outkey="obs_distinct_max"
  )

The ``existence`` and ``direct_count`` observables ignore weights.
The ``distinct_count`` observable uses weights as identifiers.

.. list-table::
  :header-rows: 1
  :widths: 25 75

  * - ``obs``
    - What the observer reports for one frame
  * - ``existence``
    - ``1`` if any atom is within the radius, otherwise ``0``
  * - ``direct_count``
    - How many atoms are within the radius
  * - ``distinct_count``
    - How many *different* weight values are within the radius. Pair it with a discrete
      weight such as ``atomic_id`` or ``residue_id``

Weight-based observables use the weight of every atom they see.

.. list-table::
  :header-rows: 1
  :widths: 25 75

  * - ``obs``
    - What the observer reports for one frame
  * - ``mean_distance``
    - Weighted mean distance from the observer to the atoms it sees
  * - ``cumulative_weight``
    - Sum of the weights within the radius
  * - ``density``
    - That sum divided by the volume of the observation sphere
  * - ``dispersion``
    - Weighted mean pairwise distance among the observed atoms
  * - ``eccentricity``
    - Distance from the observer to the weighted centre of mass of what it sees
  * - ``radius_of_gyration``
    - Weighted radius of gyration of the observed atoms

.. note::

  ``distinct_count`` counts at most 1000 distinct weights per observer
  per frame, comparing float32 values for equality. Use discrete identifiers
  that remain distinct after conversion to float32. For weighted distances
  and centers, choose positive weights to avoid a zero denominator.
  ``eccentricity`` returns the cutoff for an empty neighborhood or zero
  total weight.


Choosing the weight
-------------------

The weight is what makes two otherwise identical features describe different chemistry.
The following weights use topology information or a constant.

.. list-table::
  :header-rows: 1
  :widths: 25 75

  * - ``weight_type``
    - Per-atom value
  * - ``atomic_id``
    - The atom's index in the loaded topology
  * - ``residue_id``
    - The residue index in the loaded topology
  * - ``atomic_number``
    - The element's atomic number
  * - ``mass``
    - Atomic mass
  * - ``radius``
    - Van der Waals radius (Alvarez, 2013)
  * - ``electronegativity``
    - Pauling electronegativity
  * - ``hydrophobicity``
    - Absolute electronegativity difference from carbon. Carbon gives zero and oxygen gives 0.89. A high value does not imply a hydrophobic site.
  * - ``uniformed``
    - A constant for every atom, ``1`` by default (pass ``manual_weight`` to change it)
  * - ``heavy_atom``
    - ``1`` for every non-hydrogen atom
  * - ``backboneness``
    - ``1`` for backbone atoms (``N``, ``CA``, ``C``, ``O``, ``HA``, ``HN``)
  * - ``sidechainness``
    - ``1`` for everything that is not backbone
  * - ``atom_type``
    - ``1`` for atoms of one element. Requires ``element_type`` (an atomic number)

Open Babel perceives the following properties. Compatible built-in
features can share chemical perception work.

.. list-table::
  :header-rows: 1
  :widths: 25 75

  * - ``weight_type``
    - Per-atom value
  * - ``aromaticity``
    - ``1`` for aromatic atoms
  * - ``ring``
    - ``1`` for atoms in a ring
  * - ``hybridization``
    - Hybridization state as an integer (1 = sp, 2 = sp2, 3 = sp3)
  * - ``hbond_donor``
    - ``1`` for hydrogen-bond donors
  * - ``hbond_acceptor``
    - ``1`` for hydrogen-bond acceptors

``partial_charge`` is the remaining option, and the only one with a caveat in both
directions.

.. warning::

  As a dynamic weight, ``partial_charge`` always reads the charges carried by the topology,
  with both signs kept. The ``charge_type`` and ``keep_sign`` arguments of
  :class:`PartialCharge <nearl.features.PartialCharge>` are not forwarded through
  ``weight_type``. A topology without charges (a PDB, for instance) therefore has nothing to
  offer here, and where charges do exist, positive and negative contributions cancel when
  they land on the same grid point. Register a standalone
  :class:`PartialCharge <nearl.features.PartialCharge>` feature when a specific charge source
  (such as `ChargeFW2 <https://github.com/sb-ncbr/ChargeFW2>`_) or a single polarity
  is needed.

.. code-block:: python

  # Spread unit weights on carbons only
  nearl.features.DensityFlow(
    selection=":LIG", weight_type="atom_type", element_type=6, agg="mean", outkey="df_carbon"
  )

  # Give every atom the same weight of 2.5
  nearl.features.MarchingObservers(
    selection=":LIG", obs="cumulative_weight", weight_type="uniformed", manual_weight=2.5,
    agg="mean", outkey="obs_weight_sum"
  )


Choosing the aggregation
------------------------

The aggregation turns the ``F`` values at a grid point into the number that is finally stored.

.. list-table::
  :header-rows: 1
  :widths: 25 75

  * - ``agg``
    - Reduction over the time window
  * - ``mean``
    - Average over the window
  * - ``standard_deviation``
    - Square root of the population variance
  * - ``variance``
    - Mean squared deviation from the mean (divisor ``F``)
  * - ``median``
    - Middle value, less sensitive to a single outlying frame
  * - ``max``
    - Largest value seen in the window
  * - ``min``
    - Smallest value seen in the window
  * - ``information_entropy``
    - Shannon entropy in bits using 16 bins over the local range, zero for a constant series
  * - ``drift``
    - Least-squares slope against frame index, zero for a single frame

A positive drift means the measured value tends to increase with frame
index. Divide by the time between sampled frames to express this slope
per unit time. A nonzero slope alone does not establish a physical cause.

Put it together
---------------

The following script registers both dynamic features with several weights and aggregations,
runs the featurization and prints a summary of the HDF5 output. Use the CUDA
environment and example data cache described in :doc:`quick_start`.

.. literalinclude:: _static/dynamic_features.py
  :language: python

Example output for the supplied trajectory and one ligand focus follows.
Exact values can vary with chemical perception and floating-point reductions.

.. code-block:: text

  outkey                             shape       min       max
  df_arom_mean            (10, 32, 32, 32)     0.000     0.010
  df_mass_mean            (10, 32, 32, 32)     0.000     0.183
  df_mass_std             (10, 32, 32, 32)     0.000     0.066
  obs_density_mean        (10, 32, 32, 32)     0.000     0.944
  obs_distinct_max        (10, 32, 32, 32)     0.000    23.000
  obs_rog_drift           (10, 32, 32, 32)    -0.412     0.430

The leading dimension is the number of frame slices, and ``obs_rog_drift`` is negative
where the local radius of gyration trends downward. Both atom motion and
changes in neighborhood membership can contribute. See :doc:`intro_visual` for
ways to inspect the resulting grids.

.. note::

  :download:`Download Python source code for local execution <_static/dynamic_features.py>`


Limits to keep in mind
----------------------

- ``Featurizer`` raises ``ValueError`` for windows longer than **65,535 frames**.
  Device memory can limit the practical window size well before that.
- At most **9999 atoms** per frame are carried into the box. A denser selection is truncated
  with a warning. Excluding solvent (``mask="!:T3P"`` on the loader, or a ``selection`` that
  omits it) is the usual remedy.
- In verbose mode, Nearl warns when a frame has no atoms in the box.
  Check the focus, selection and padding before interpreting empty regions.
