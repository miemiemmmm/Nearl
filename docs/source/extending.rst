Package a feature and its operator
==================================

Start with a working Python feature. Add a named constructor when several
workflows need to create it from configuration. Add a compiled operator
only after measuring a bottleneck. Registration, query sharing and grouped
execution are independent choices.

Run the example package
-----------------------

With Nearl installed, a C++17 compiler and a trusted environment, run these
commands at the root of the source checkout.

.. code-block:: bash

   python -m pip install ./examples/native_feature
   python -I examples/native_feature/check.py

The check loads an installed entry point, runs two channels and reads
the resulting HDF5 datasets. Two frames with two nonzero weights each
give 4 for the full selection and 2 for the first atom. A second focus
outside the structure gives 0 for both. No GPU is required.

In your own package use the same four-file layout. Keep the module name
in the entry point, the extension name in the build and the Python imports
consistent.

.. code-block:: text

   examples/native_feature/
       pyproject.toml           package metadata and discovery
       setup.py                 extension build
       nearl_example_count.py   feature, reference and adapter
       count.cpp                compiled operator

Define the Python behavior first
--------------------------------

The package counts nonzero frame-atom weights. Padding has weight zero.
A real atom with weight zero also contributes nothing. This distinction
matters if you intend to count atoms regardless of their weight.

.. literalinclude:: ../../examples/native_feature/nearl_example_count.py
   :language: python

The Python ``run`` method supplies the reference result. Here
``shared_query=True`` opts this exact class into the inherited dynamic query.
The operator takes up to eight adjacent channels. Its packer returns a
one-element tuple containing a list of arrays of possibly different lengths.
See :ref:`ordered-operators` for the grouping and fallback rules.

Bind the C++ implementation
---------------------------

.. literalinclude:: ../../examples/native_feature/count.cpp
   :language: cpp

The binding converts and checks arrays with the GIL held. The native loop
uses only raw views and writes into owned output. The Python owners remain
alive until the GIL is reacquired. One result is returned per input channel.

For a CUDA operator use the same backend key on the class and registration.
The extension must select the device, check errors, synchronize its work
and return host-readable results. A backend name alone does not provide
a CUDA stream or manage memory. Custom DLPack output goes through the
per-feature implementation. Retain the Python fallback when a compiled
operator is unavailable. See :ref:`native-operators`.

Distribute and discover
-----------------------

.. literalinclude:: ../../examples/native_feature/pyproject.toml
   :language: toml

.. literalinclude:: ../../examples/native_feature/setup.py
   :language: python

The entry point names the class directly. For local definitions use
:ref:`feature-registration`. For installed packages call
``discover_features()`` before creating feature specs. Discovery imports
code from installed distributions, so use only trusted environments.
Test a clean installation outside the package source. Check repeated
discovery, name collisions, empty inputs and fallback behavior before
distributing the package. See :ref:`feature-discovery`.
