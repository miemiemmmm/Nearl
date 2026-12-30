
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


.. _native-chemistry:

Optional native chemistry
~~~~~~~~~~~~~~~~~~~~~~~~~

For Linux development checkouts, build the optional extension against the
same Open Babel 3 headers, shared library and C++ ABI as the active Python
bindings. With development headers installed:

.. code-block:: bash

   make -C src chem_actions
   cp src/chem_actions.so nearl/
   python -c "import openbabel; from nearl import chem_actions; print(chem_actions.version)"

The build checks for bundled headers first, then the active Python prefix.
It uses GNU nm to detect the C++ ABI of the selected library. For a custom
location, set OPENBABEL_ROOT to the prefix matching the Python bindings.
Rebuild when changing environments. The standard installation does not require Open Babel headers.

With a compatible extension, built-in feature sets automatically read pytraj topology columns
and build a private molecule in C++. The first label request computes
aromaticity, ring membership, hybridization, donor and acceptor flags.
The GIL remains held during Open Babel calls to serialize perception.
No charge model is changed. Custom topologies, existing Python molecules,
unsupported bindings and ordinary direct feature calls keep the Python path.
Set ``NEARL_NATIVE_CHEM=0`` to disable the extension.

.. _feature-registration:

Feature plugins
~~~~~~~~~~~~~~~

Import your plugin module or discover installed feature packages before use. For example,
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

Constructor registration alone does not enable native batching for custom classes. The ordinary
cache, query, run and dump hooks apply. With multiple producers, keep mutable
trajectory state private to each feature clone and pass all inputs needed by
the consumer through the query result. Register classes before starting workers.

Mixed channel execution
~~~~~~~~~~~~~~~~~~~~~~~

By default each producer plans
contiguous runs of four to eight built-in DensityFlow channels. A run must
share coordinates and match the existing grid, aggregation, hook and memory
checks. For example, four compatible densities, a MarchingObservers channel
and four more compatible densities execute in three operations in that order.
An incompatible run falls back to individual calls. Longer runs are left
unchanged. Custom queries retain the ordinary lazy path for the whole window.

Run benchmarks/multichannel.py with --pipeline --mixed --float64 to measure
seven density channels followed by a cumulative-weight observer.

.. _ordered-operators:

Opting into ordered execution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A feature class can explicitly delegate its computation to a registered
operator. Use the same backend and operation names on both sides. Register
operators before starting the engine. A missing operator leaves the ordinary
``run`` path available, including on CPU-only installations.

.. code-block:: python

    import numpy as np
    from nearl.backends import FeatureCapabilities, backends
    from nearl.features import DynamicFeature
    from nearl.plugins import register_feature

    @register_feature("example.total")
    @FeatureCapabilities("cpu", "example.total", shared_query=True)
    class Total(DynamicFeature):
        def __init__(self, **options):
            options.setdefault("outshape", (None,))
            super().__init__(**options)

        def run(self, coords, weights):
            return np.sum(weights, dtype=np.float64)

    @backends.register("cpu", "example.total", min_channels=2, max_channels=8)
    def totals(batch):
        return [feature.run(*args) for feature, args in batch]

This example illustrates the contract with a reference implementation. The
consumer calls the operator once with a tuple of ordered ``(feature, args)``
pairs. Return an owned sequence or array with one result per channel. Finish
using borrowed inputs before returning. Do not retain or modify feature
state, read producer caches or reuse output storage while a writer owns it.
Use the query arguments for sample data. An optional ``compatible(batch)``
predicate runs on the consumer. False falls back to individual calls.
Exceptions propagate without retry. Operators must be equivalent to ``run``.

Both channel limits default to one. Single-channel operators run separately.
For larger limits only adjacent runs of the same operator within the inclusive
limits are grouped. An oversized run falls back intact. Opting in to grouping
allows those queries to be collected together. Unrelated features stay in
order. DLPack output uses the ordinary per-feature path for custom classes.

Capabilities apply only to the decorated class. Subclasses must opt in again.
Changing query or run methods, including inherited implementations reached
through super(), disables the registered operator. Producer-specific query
overrides also disable it for that batch. Shared queries
are independent of operator registration. Use ``@FeatureCapabilities(shared_query=True)``
only on a dynamic feature inheriting an unmodified built-in query. All features
in the window must qualify. Geometry, selection, residue expansion and atom
limits still have to match within a group. Use one-dimensional integer residue
IDs safely convertible to NumPy intp and boolean selection masks. Other
representations, including string residue labels, use the reference query. Custom consumers receive private
writable coordinates. The existing shared query and density environment
switches retain their meanings.

.. _feature-discovery:

Third-party feature packages
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An installed package can advertise a concrete Feature subclass in its
``pyproject.toml``. The entry point names the class directly.

.. code-block:: toml

    [project.entry-points."nearl.features"]
    "example.nonzero" = "nearl_example_count:NonzeroWeights"

Run discovery once during setup, before starting producers. This loads
installed packages in the group. Only use trusted environments. Nearl does
not scan packages at import time or when an unknown feature name is requested.

.. code-block:: python

    from nearl.plugins import discover_features, FeatureSpec

    names = discover_features()
    engine.register_features([
        FeatureSpec("example.nonzero", outkey="n", weight_type="atomic_number")
    ])

Use ``FeatureRegistry().discover()`` for a separate constructor namespace.
Names are returned in sorted order. Repeated discovery of the same classes
is supported. Repeated entries with identical names and targets load once.
A name with competing targets raises ValueError before imports. Conflicting
class mappings also raise ValueError. Class mappings are staged before publication. Python module
imports and their side effects, including operator registration, cannot be
rolled back. A package using entry points need not call ``register_feature``.

.. _native-operators:

Native operator adapters
~~~~~~~~~~~~~~~~~~~~~~~~

Use ``backends.register_native`` for a separately compiled callable. The packer
receives the same ordered batch as a Python operator and returns a tuple of
positional arguments. It can group arrays without exposing Python feature
objects to the compiled extension.

.. code-block:: python

    from nearl.backends import backends
    from _nearl_count import count

    def pack(batch):
        return ([weights for _, (_, weights) in batch],)

    backends.register_native("cpu", "example.nonzero", count,
                             pack=pack, max_channels=8)

The backend name is a dispatch key. The extension owns device selection,
error checking and synchronization. A CUDA binding follows the same contract
and must return host-readable results before the call completes. Release the
GIL only around work with stable native buffers. Keep Python owners alive for
the entire call. Use a compatibility predicate for shape or dtype restrictions.
Do not register an unavailable kernel. Keep a working per-feature implementation
for fallback, including DLPack output.

The standalone package in ``examples/native_feature`` counts nonzero weights
over all frames, excluding zero padding. With Nearl installed, run the following
from the repository root in an isolated environment with a C++17 compiler.

.. code-block:: shell

    python -m pip install ./examples/native_feature
    python -I examples/native_feature/check.py
