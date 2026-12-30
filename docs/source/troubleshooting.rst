Troubleshooting
===============

Why does importing Nearl work but a voxel calculation fail?
--------------------------------------------------------------------------

Print ``nearl.__file__`` and the paths from :doc:`install_valid`. A source
checkout can shadow the installed package. If ``all_actions`` is absent,
check whether ``nvcc`` was visible **during the build**. If loading fails
with a missing ``libcudart``, check the toolkit library path in the runtime
shell. For an incompatible kernel image, rebuild for the compute capability
of the GPU that will execute the job.

Why is a selection empty?
--------------------------------------------------------------------------

Inspect one loaded trajectory with ``traj.top.select(":LIG")``. Residue names
depend on the input. Check atom indices after applying the loader mask.
Inspect the coordinates and focus in the same frame and units. A ligand
split across periodic boundaries may require imaging before featurization.

Why did output grow on the second run?
--------------------------------------------------------------------------

HDF5 output can append to an existing dataset. Choose a fresh file for a
repeat experiment. Use one writer per file and keep every output key unique.
Check the leading sample count across all channels before training.

Why does memory grow during training?
--------------------------------------------------------------------------

Both MemoryWriter and DLPackWriter keep batches when you call ``run()``.
Consume ``iter_batches()`` instead and release references, including tensor
views. Start with a single producer and one row per batch. If a single
sample still fails, inspect the grid size, channel count and frame window.
See :doc:`modules_featurizer` for limits and stream cleanup.

Where is my installed plugin?
--------------------------------------------------------------------------

Check the active Python environment, the ``nearl.features`` entry point
and the case of the registered name. Call ``discover_features()`` explicitly
in a trusted environment before constructing features. Resolve conflicting
targets for the same name before retrying in a fresh process.
