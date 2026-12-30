Choose an output path
=====================

Choose the destination before building the featurizer. Pass ``writer=``
as a separate keyword and omit ``outfile`` when using a batch writer.
For a new saved dataset start with ``HDF5Writer``. For online training,
start with ``iter_batches()``. Give each channel a unique nonempty ``outkey`` and a fixed result shape.

.. list-table::
   :header-rows: 1
   :widths: 29 30 41

   * - Goal
     - Interface
     - Behavior
   * - Preserve a custom dump hook
     - Existing ``outfile`` API
     - Calls the feature's dump method
   * - Save aligned datasets
     - ``HDF5Writer`` and ``run()``
     - Appends float32 rows to one file
   * - Keep NumPy arrays
     - ``MemoryWriter`` and ``run()``
     - Retains all batches for the run
   * - Train as batches arrive
     - ``iter_batches()`` with MemoryWriter or DLPackWriter
     - Yields host arrays or PyTorch CUDA tensors and bypasses writer callbacks

Check four channels against NumPy
---------------------------------

:download:`Download channel_outputs.py <_static/channel_outputs.py>`.
The script needs a Nearl CUDA build and one GPU. It creates three
one-carbon structures locally. A batch size of two exercises a final
one-row batch. All four channels use the same positions and differ only
in their atomic weights.

.. code-block:: bash

   python channel_outputs.py

Pass ``--torch`` to include DLPackWriter with CUDA-enabled PyTorch. The
script reads tensors back to the CPU solely to verify the result. In a
training loop you can pass the tensors directly to the model. The expected
grid comes from the Gaussian weights at the center and its six nearest
neighbors. Each sample has shape ``(9, 9, 9)``.

.. literalinclude:: _static/channel_outputs.py
   :language: python

Keep rows aligned
-----------------

Use ``batch.trajectory_ids``, ``batch.frame_indices`` and
``batch.observer_indices`` to associate predictions with inputs. Sample
IDs count consumption order. Multiple producers can change that order.
HDF5Writer writes feature datasets. If you also need identifiers, persist
them alongside the rows in a custom writer. See :ref:`batch-writers`.

Check numerical validity before storage. The HDF5 path can replace NaNs
with zero. Finite values on disk alone cannot establish that the producer
returned finite values. Memory and DLPack paths expose raw values.

Bound memory during training
----------------------------

Use the iterator with ``closing``, especially when leaving early. Release
references to each batch and any slices you keep from it. Taking a small
view can keep the entire allocation alive. Indexing a writer after
``run()`` concatenates retained batches into another allocation.

For eight float32 channels the grid output alone is 1 MiB per sample at
32 cubed, 8 MiB at 64 cubed and 64 MiB at 128 cubed. Multiply by rows per
batch and account for queued batches, input coordinates, kernel scratch
and model activations separately. See :ref:`cuda-batches` for device
selection and fallback copies.

Writer reference
----------------

.. autoclass:: nearl.io.HDF5Writer

.. autoclass:: nearl.io.MemoryWriter

.. autoclass:: nearl.io.DLPackWriter

.. autoclass:: nearl.io.BaseWriter
   :members:

.. autoclass:: nearl.io.ResultBatch

.. autofunction:: nearl.io.readdata
