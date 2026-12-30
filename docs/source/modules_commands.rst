Commands
--------

CUDA results and lifetime
~~~~~~~~~~~~~~~~~~~~~~~~~

Voxelization, frame observation, density flow, marching observers, aggregation,
and summation initialize the shared context on first use and stage inputs in
reusable pinned memory. Public calls still return completed arrays or scalars.
Results are copied into ordinary NumPy arrays during collection; the context reuses one pinned
output buffer for asynchronous device-to-host transfers.

The extension also provides internal ``_dispatch_<action>`` entry points for all
six actions. These return a handle whose ``result()`` waits for completion. Only
one handle may be in flight on the context: collect it before another dispatch
or ``finalize_context()``. Dropping an unfinished handle waits before releasing
its memory. Summation copies its partial sums asynchronously and combines them
on the CPU during collection.

CUDA index limits
~~~~~~~~~~~~~~~~~

For nonempty Gaussian voxelization and density flow inputs, including DLPack
outputs, keep ``cutoff / spacing`` below 645. At radius 645 an atom on a lattice
point can span 1291 points per axis in the padded normalization box, exceeding
the signed 32-bit index range even for a single output voxel. The check uses
the worst-case center and applies before clipping. Spacing must be a normal
positive float32 value and the padded dimensions must fit the index range.
Frame observation and marching observers do not use this box.

``nearl.all_actions.aggregate`` accepts a matrix of shape ``(frames, grid_points)``
with up to 65535 frames, at least one grid point and at most 2147483647
elements. The output length must also fit a signed 32-bit index. Zero frames
return one zero per grid point. Unsupported index ranges raise ``ValueError``
before dispatch. Exceeding the frame limit still raises ``RuntimeError``.

.. automodule:: nearl.commands
   :members:
   :undoc-members:
   :show-inheritance:
