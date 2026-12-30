Train a small 3D CNN on feature grids
=====================================

A Nearl grid dataset has shape ``(samples, x, y, z)``. PyTorch's
``Conv3d`` expects a channel axis immediately after the batch axis. Stacking
the ligand and alanine grids on axis 1 gives ``(samples, 2, x, y, z)``.
Keep this channel order when applying a trained model.

Run a training check on the CPU
-------------------------------

This example uses PyTorch and a temporary HDF5 file with the same two
channel names as :doc:`tutorial6`. The inputs are synthetic. A fixed ligand
peak marks the center. The alanine peak lies on the left for class 0 and on
the right for class 1. This makes it possible to verify label alignment by
comparing the two candidate peak positions before training.

.. code-block:: bash

   python tutorial5_train.py

Expect a finite loss that decreases over ten updates. To read actual
mass grids, generate ``sites.h5`` with :doc:`tutorial6` and run
``python tutorial5_train.py --features sites.h5``. That file has two
rows. The same peak comparison works with both unit peaks and atomic
masses.

.. literalinclude:: _static/tutorial5_train.py
   :language: python

:download:`Download the training example <_static/tutorial5_train.py>`

Compare the initial and final losses to check whether the optimizer reduced
the loss on this repeated batch. This check does not measure how well the
model generalizes to new molecules.

Use your own data
-----------------

#. Adjust the row count to match your feature file and replace the example
   peak assertion with a check of your labels. Supply one integer class
   label per row under ``label``, or join labels by sample identity before
   calling ``read_batch``. Nearl does not infer training labels from grids.
#. Verify the mapping from rows to structures. If producers run in parallel,
   arrival order may differ from loader order. Preserve sample metadata when
   generating features.
#. Split by trajectory or molecular system before drawing training and
   validation windows. Evaluate on held-out systems. The example's left/right
   label depends on orientation, so reflecting the grids would change it.
#. Read slices that fit in memory. The example uses 9 × 9 × 9 inputs and
   pools to 3 × 3 × 3. Adjust the linear layer or use adaptive pooling for
   other grid shapes.
