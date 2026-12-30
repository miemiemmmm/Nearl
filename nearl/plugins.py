"""Explicit, import-driven registration of feature classes.

Only constructors are registered. Registration never grants permission to bypass
a plugin's cache, query, run or dump methods.
"""

from . import features


class FeatureRegistry:
    """An isolated registry. Populate it before starting producer threads."""

    def __init__(self):
        self._classes = {}

    def register(self, name):
        """Decorate a Feature subclass without wrapping or replacing it."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected a non-empty feature name")

        def register_class(cls):
            if not isinstance(cls, type) or not issubclass(cls, features.Feature):
                raise TypeError("Plugins must inherit from Feature")
            if self._classes.setdefault(name, cls) is not cls:
                raise ValueError(f"Feature already registered: {name}")
            return cls

        return register_class

    def discover(self):
        """Load installed nearl.features entry points into this registry.

        Call explicitly before starting workers. Loading executes trusted package
        code. Entry points export classes, not factories or initialization hooks.
        """
        from importlib import metadata

        catalog = metadata.entry_points()
        if hasattr(catalog, "select"):
            entries = catalog.select(group="nearl.features")
        else:  # Python 3.9
            # A source tree and its installed wheel can both be visible.
            # Coalesce only identical targets, never competing implementations.
            entries = {
                (point.name, point.value): point
                for point in catalog.get("nearl.features", ())
            }.values()

        points = {}
        for entry in entries:
            if entry.name in points:
                raise ValueError(f"Duplicate feature entry point: {entry.name}")
            points[entry.name] = entry

        # Validate all classes before publishing any discovered mapping.
        # Imports can have side effects, so check against the live names after loading.
        loaded = [(name, points[name].load()) for name in sorted(points)]
        staged = FeatureRegistry()
        staged._classes.update(self._classes)
        for name, cls in loaded:
            staged.register(name)(cls)
        self._classes.update(staged._classes)
        return tuple(name for name, _ in loaded)

    def resolve(self, name):
        """Look up a class without importing modules or constructing an instance."""
        return self._classes[name]

    def create(self, name, /, **options):
        """Construct a fresh instance using the supplied constructor options."""
        return self.resolve(name)(**options)


_default = FeatureRegistry()
register_feature = _default.register
discover_features = _default.discover

for _name in (*features.__all__, "Radius", "LabelStepping"):
    _cls = getattr(features, _name)
    if isinstance(_cls, type) and issubclass(_cls, features.Feature):
        register_feature(_name)(_cls)


class FeatureSpec:
    """A named constructor for Featurizer.register_feature, resolved at registration.

    Values in options are passed through as for a direct constructor call.
    Import the plugin defining the name before registering the specification.
    """

    def __init__(self, name, /, **options):
        self.name = name
        self.options = options

    def resolve(self):
        return _default.resolve(self.name)

    def build(self):
        return self.resolve()(**self.options)
