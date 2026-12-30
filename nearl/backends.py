"""Explicit, exact-class opt-in to query sharing and ordered operators."""

from dataclasses import dataclass
from typing import Callable, Optional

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
        cls._nearl_contract = (self, cls.query, cls.run)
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


def _unchanged(feature):
    contract = _contract(type(feature))
    return (
        contract is not None
        and "run" not in vars(feature)
        and "query" not in vars(feature)
        and type(feature).query is contract[1]
        and type(feature).run is contract[2]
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

    def resolve(self, feature):
        """Return the operator declared on this exact class, or None for run()."""
        contract = _contract(type(feature))
        if contract is None:
            return None
        spec = contract[0]
        return self._operators.get((spec.backend, spec.operation))


backends = BackendRegistry()
