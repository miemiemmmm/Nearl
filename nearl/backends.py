"""Explicit, exact-class opt-in to query sharing and ordered operators."""

from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional

from .features import _BUILTIN_QUERIES, DynamicFeature, Feature


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a non-empty backend and operation name")
    return value


def _inherits_dynamic_query(cls):
    # DensityFlow and MarchingObservers delegate through super(). A mixin
    # later in the MRO can change the query even if cls.query looks standard.
    for base in cls.__mro__:
        if base is DynamicFeature:
            return True
        if base not in _BUILTIN_QUERIES and "query" in vars(base):
            return False
    return False


_MISSING = object()


def _implementations(cls, name):
    # A wrapper can stay unchanged while a method reached via super() changes.
    return tuple(vars(base).get(name, _MISSING) for base in cls.__mro__)


class _Contract(NamedTuple):
    spec: "FeatureCapabilities"
    query: tuple
    run: tuple


@dataclass(frozen=True)
class FeatureCapabilities:
    """Decorate a concrete Feature class. Subclasses must opt in separately."""

    backend: Optional[str] = None
    operation: Optional[str] = None
    shared_query: bool = False

    def __post_init__(self):
        if self.backend is not None or self.operation is not None:
            _name(self.backend)
            _name(self.operation)
        if not isinstance(self.shared_query, bool):
            raise TypeError("shared_query must be a bool")

    def __call__(self, cls):
        if not isinstance(cls, type) or not issubclass(cls, Feature):
            raise TypeError("Capabilities require a Feature subclass")
        if self.shared_query and not _inherits_dynamic_query(cls):
            raise TypeError("Shared queries require an inherited dynamic query")
        if "_nearl_contract" in vars(cls):
            raise ValueError("Capabilities already declared")
        cls._nearl_contract = _Contract(
            self, _implementations(cls, "query"), _implementations(cls, "run")
        )
        return cls


def _contract(cls):
    # Never inherit permission to replace a query or run hook.
    return vars(cls).get("_nearl_contract")


@dataclass(frozen=True, eq=False)
class _Operator:
    compute: Callable
    compatible: Callable
    minimum: int
    maximum: int
    label: str
    prepare: Optional[Callable] = None
    device: Optional[Callable] = None


def _matches(feature, name, original):
    if name in vars(feature):
        return False
    bases = type(feature).__mro__
    return len(bases) == len(original) and all(
        vars(base).get(name, _MISSING) is method
        for base, method in zip(bases, original)
    )


def _query_unchanged(feature):
    contract = _contract(type(feature))
    return contract is not None and _matches(feature, "query", contract.query)


def _unchanged(feature):
    contract = _contract(type(feature))
    return (
        contract is not None
        and _matches(feature, "query", contract.query)
        and _matches(feature, "run", contract.run)
    )


def _always(batch):
    return True


class BackendRegistry:
    """Register synchronous operators before starting any producer threads."""

    def __init__(self):
        self._operators = {}

    def register(
        self, backend, operation, *, compatible=_always, min_channels=1, max_channels=1
    ):
        """Decorate a callable taking ordered (feature, query_args) pairs."""
        key = _name(backend), _name(operation)
        if not callable(compatible):
            raise TypeError("Expected a compatibility predicate")
        if (
            type(min_channels) is not int
            or type(max_channels) is not int
            or not 1 <= min_channels <= max_channels
        ):
            raise ValueError("Invalid channel limits")

        def register_operator(compute):
            if not callable(compute):
                raise TypeError("Expected a callable operator")
            if key in self._operators:
                raise ValueError(f"Operator already registered: {key}")

            def accepts(batch):
                return all(_unchanged(f) for f, _ in batch) and compatible(batch)

            self._operators[key] = _Operator(
                compute, accepts, min_channels, max_channels, ".".join(key)
            )
            return compute

        return register_operator

    def register_native(
        self,
        backend,
        operation,
        kernel,
        *,
        pack,
        compatible=_always,
        min_channels=1,
        max_channels=1,
    ):
        """Bind one synchronous extension call per group of compatible features.

        pack receives ordered (feature, args) pairs and returns positional
        arguments. The kernel must return owned host results in channel order.
        DLPack output uses the ordinary per-feature run method.
        """
        if not callable(kernel) or not callable(pack):
            raise TypeError("Expected a callable kernel and argument packer")

        @self.register(
            backend,
            operation,
            compatible=compatible,
            min_channels=min_channels,
            max_channels=max_channels,
        )
        def invoke(batch):
            args = pack(batch)
            if not isinstance(args, tuple):
                raise TypeError("Native operator pack must return a tuple")
            return kernel(*args)

    def resolve(self, feature):
        """Return the operator declared on this exact class, or None for run()."""
        contract = _contract(type(feature))
        if contract is None:
            return None
        spec = contract.spec
        return self._operators.get((spec.backend, spec.operation))


backends = BackendRegistry()
