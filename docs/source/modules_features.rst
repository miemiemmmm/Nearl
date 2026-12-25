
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

Feature plugins
~~~~~~~~~~~~~~~

Import your plugin module explicitly before registering its name. For example,
a separate module can declare a mass channel restricted to a selection.

.. code-block:: python

    from nearl.features import Mass
    from nearl.plugins import FeatureSpec, register_feature

    @register_feature("example.carbon_mass")
    class CarbonMass(Mass):
        def __init__(self, **options):
            super().__init__(selection="@/C", **options)

    engine.register_features([
        FeatureSpec("example.carbon_mass", outkey="carbon"),
        FeatureSpec("DensityFlow", weight_type="mass", outkey="flow"),
        Mass(outkey="all"),
    ])

Built-in names match their class names. Names are case sensitive. Each spec
constructs a new feature during registration, before its hook runs. Constructor
arguments pass through unchanged. Unknown names raise KeyError and conflicting
registrations raise ValueError. Existing instances still work directly.
For a private namespace use FeatureRegistry from nearl.plugins, decorate with
its register method and pass instances returned by its create method to the engine.

Registration does not enable native batching for custom classes. The ordinary
cache, query, run and dump hooks apply. With multiple producers, keep mutable
trajectory state private to each feature clone and pass all inputs needed by
the consumer through the query result. Register classes before starting workers.

Mixed channel execution
~~~~~~~~~~~~~~~~~~~~~~~

With NEARL_SHARED_QUERY=1 and NEARL_BATCH_DENSITY=1 each producer plans
contiguous runs of four to eight built-in DensityFlow channels. A run must
share coordinates and match the existing grid, aggregation, hook and memory
checks. For example, four compatible densities, a MarchingObservers channel
and four more compatible densities execute in three operations in that order.
An incompatible run falls back to individual calls. Longer runs are left
unchanged. Custom queries retain the ordinary lazy path for the whole window.

Run benchmarks/multichannel.py with --pipeline --mixed --float64 to measure
seven density channels followed by a cumulative-weight observer.
