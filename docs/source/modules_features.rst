
.. .. _module_features:
.. _nearl.features:
.. _nearl.features.Feature:
.. _nearl.features.MarchingObservers: 
.. .. _nearl.features.DensityFlow:

Feature
----------

.. automodule:: nearl.features
   :members:
   :undoc-members:
   :show-inheritance:

.. .. autoclass:: nearl.features.Feature
   :members:
   :undoc-members:
   :show-inheritance:


Optional native chemistry
~~~~~~~~~~~~~~~~~~~~~~~~~

For Linux development checkouts, build the optional extension against the
same Open Babel 3 headers, shared library and C++ ABI as the active Python
bindings. With development headers installed:

.. code-block:: bash

   make -C src chem_actions
   cp src/chem_actions.so nearl/
   python -c "import openbabel; from nearl import chem_actions; print(chem_actions.version)"
   export NEARL_NATIVE_CHEM=1

The build checks for bundled headers first, then the active Python prefix.
It uses GNU nm to detect the C++ ABI of the selected library. For a custom
location, set OPENBABEL_ROOT to the prefix matching the Python bindings.
Rebuild when changing environments. The standard installation does not require Open Babel headers.

With this switch, built-in feature sets can read pytraj topology columns
and build a private molecule in C++. The first label request computes
aromaticity, ring membership, hybridization, donor and acceptor flags.
The GIL remains held during Open Babel calls to serialize perception.
No charge model is changed. Custom topologies, existing Python molecules,
unsupported bindings and ordinary direct feature calls keep the Python path.
Measure cold and warm caches separately before enabling this option.
