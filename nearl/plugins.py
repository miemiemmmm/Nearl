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

    def resolve(self, name):
        """Look up a class without importing modules or constructing an instance."""
        return self._classes[name]

    def create(self, name, /, **options):
        """Construct a fresh instance using the supplied constructor options."""
        return self.resolve(name)(**options)


_default = FeatureRegistry()
register_feature = _default.register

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
