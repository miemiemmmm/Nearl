Interpreting a feature grid
===========================

A grid can answer several different questions about the same atoms.
For example, choose a ligand as the focus and protein atoms as the selection.

* **Mass** records the distribution of atomic mass in one snapshot. The
  default snapshot is the first frame of the window
  (``frame_offset=0``).
* **DensityFlow** with ``weight_type="mass"`` and ``agg="mean"`` averages the
  mass grids of all frames in the window.
* **MarchingObservers** with ``obs="existence"`` and ``agg="mean"`` gives the
  fraction of frames in which at least one selected atom was within the
  observation radius of each grid point.

The last quantity is dimensionless. A value of 0.8 means that the neighborhood
was occupied in 80% of frames. It does not identify which atom was present.
See :doc:`intro_dynfeat` for the available weights, observables and reductions.

Where is a grid point?
----------------------

The last three array axes are ``(x, y, z)``, with ``z`` varying fastest in
C order. Use the same length unit for coordinates, spacing, padding, cutoff
and Gaussian width (usually Å). For dimensions :math:`\mathbf{D}=(D_x,D_y,D_z)`
and scalar spacing :math:`h`, the box lengths are :math:`h\mathbf{D}`.
For a rectangular box, choose lengths with the same length-to-count ratio
on every axis. Nearl takes the mean of the three ratios when deriving spacing.

For focus :math:`\mathbf{f}`, the sample at zero-based index
:math:`\mathbf{i}=(i,j,k)` has trajectory coordinates

.. math::

   \mathbf{g}_{\mathbf{i}} = \mathbf{f}
      + h\left(\mathbf{i} - \frac{\mathbf{D}-\mathbf{1}}{2}\right).

For 32 samples along an axis at 0.5 Å spacing, the box is 16 Å wide.
The first and last samples lie at offsets of −7.75 and +7.75 Å.
The two samples nearest the focus lie at −0.25 and +0.25 Å.
With an odd number of samples the focus falls on the middle sample.

The built-in grid query translates atoms into local coordinates where
index zero sits at the origin. When calling ``nearl.commands.frame_voxelize``
directly, supply local coordinates using
``xyz - focus + (np.asarray(dimensions) - 1) * spacing / 2``.
Applying this translation twice shifts the feature.

For mask and index foci, the featurizer computes the geometric center of the
specified atoms in the **first frame of each window** and holds it fixed
throughout that window. If the structure crosses a periodic boundary,
image it consistently before computing centers. Align the trajectory first
if rigid-body rotation would obscure the motion of interest.

Which atoms contribute?
-----------------------

The spatial query crops atoms to the box plus ``padding``. The default
padding follows the cutoff when neither the feature nor the featurizer
sets it. Reducing padding can remove contributors near a face.

With ``byres=True``, the order of selection and expansion matters.
Consider a residue with a selected carbon and an unselected oxygen
both inside the crop.

* The static ``Feature.query`` expands the crop to whole residues, then
  applies the selection. Only the carbon remains.
* ``DynamicFeature.query`` applies selection to the crop in each frame,
  then expands matching residues. Both atoms remain. The shared dynamic
  query uses this same order.

Expansion can include atoms beyond the crop. Each kernel still checks
the distance to each sample.

**Gaussian grids.** For a retained atom :math:`a` with weight :math:`w_a`,
let :math:`d_{a\mathbf{i}}` be its distance to sample :math:`\mathbf{i}`.
For cutoff :math:`R` and width :math:`\sigma`, the per-frame grid is

.. math::

   K(d) = \begin{cases}
     \exp(-d^2/(2\sigma^2)) & d < R, \\
     0 & d \ge R,
   \end{cases}
   \qquad
   G_{\mathbf{i}} = \sum_{a: Z_a > 0}
       w_a\frac{K(d_{a\mathbf{i}})}{Z_a},
   \qquad
   Z_a = \sum_{\mathbf{j}\in B} K(d_{a\mathbf{j}}).

The normalization lattice :math:`B` extends the output grid by
:math:`\lfloor (R+h)/h \rfloor` samples on each face, independently of
the atom crop padding. Only the in-grid contributions are stored.
An interior atom with complete kernel support deposits its full weight.
An atom near the boundary can deposit less. These are weights per grid
sample. Divide by :math:`h^3` if you need weight per unit volume.

**Observer grids.** Each observer measures its own neighborhood
:math:`N_{\mathbf{i}}=\{a:d_{a\mathbf{i}}\le R\}`.
An atom exactly at the cutoff counts for the observer and contributes zero
to the Gaussian grid. For positive :math:`R`, ``direct_count`` gives
:math:`|N_{\mathbf{i}}|` and ``density`` gives

.. math::

   \rho_{\mathbf{i}} =
      \frac{\sum_{a\in N_{\mathbf{i}}} w_a}{4\pi R^3/3}.

Overlapping spheres can count the same atom repeatedly. Summing this
density across grid points does not recover the total weight. For weighted
averages such as ``mean_distance``, use positive weights to avoid a zero
denominator. For an empty sphere, ``eccentricity`` returns the cutoff
while ``direct_count`` returns zero.

A numerical check
-----------------

Take a single unit-weight atom on a ``(5, 7, 9)`` grid with spacing 1 Å,
cutoff 1.1 Å and Gaussian width 1 Å. At local position ``(2, 3, 4)``, the
atom contributes to its own sample and its six axial neighbors.
The center receives :math:`1/(1+6e^{-1/2}) \approx 0.21556` and the grid
sums to one. Move the atom to ``(0, 3, 4)``. The sample at the atom
still receives 0.21556 and the grid sum drops to about 0.86926 because
one neighbor falls outside the output. This is a useful check on boundary handling.

Reading a time series
---------------------

At each fixed sample, let :math:`y_t` denote the per-frame result for
:math:`t=0,\ldots,F-1`. The variance uses the population denominator
:math:`F`. Drift fits a line to the frame indices and returns its slope.

.. math::

   \mathrm{variance} = \frac{1}{F}\sum_t (y_t-\bar y)^2,
   \qquad
   \mathrm{drift} =
   \frac{\sum_t (t-\bar t)(y_t-\bar y)}
        {\sum_t (t-\bar t)^2}.

For counts ``[0, 1, 2]`` the mean is 1, variance is 2/3 and drift is
+1 atom per sampled frame. Reversing the sequence changes only the sign
of the drift among these three statistics. Nearl returns zero drift for
one frame. Divide the slope by the time between retained frames to compare
uniformly sampled trajectories with different sampling intervals.
