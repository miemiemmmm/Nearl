"""Public registration and configuration contract for feature plugins."""

import pytest

from nearl import features
from nearl.featurizer import Featurizer
from nearl.plugins import FeatureRegistry, FeatureSpec, register_feature


def test_builtin_specs_and_instances_can_mix():
    engine = Featurizer(dict(dimensions=8, spacing=1, cutoff=2, device_context=False))
    existing = features.Mass(outkey="mass")
    spec = FeatureSpec("DensityFlow", weight_type="mass", outkey="density")
    engine.register_features([existing, spec])
    assert engine.FEATURESPACE[0] is existing
    assert type(engine.FEATURESPACE[1]) is features.DensityFlow
    assert engine.FEATURESPACE[1] is not spec.build()
    for name in features.__all__:
        cls = getattr(features, name)
        if isinstance(cls, type) and issubclass(cls, features.Feature):
            assert FeatureSpec(name).resolve() is cls


def test_local_registry():
    registry = FeatureRegistry()

    @registry.register("local")
    class Descriptor(features.Feature):
        pass

    assert type(registry.create("local", outkey="x")) is Descriptor
    with pytest.raises(KeyError, match="local"):
        FeatureSpec("local").build()
    with pytest.raises(ValueError, match="local"):
        registry.register("local")(features.Mass)
    with pytest.raises(TypeError):
        registry.register("invalid")(object)
    with pytest.raises(ValueError):
        registry.register(" ")(Descriptor)


class DescriptorWithHook(features.Feature):
    def hook(self, engine):
        self.engine = engine


def test_plugin_registration_preserves_class_and_legacy_hooks():
    Descriptor = register_feature("tests.descriptor")(DescriptorWithHook)
    assert Descriptor is DescriptorWithHook
    engine = Featurizer(dict(dimensions=8, spacing=1, cutoff=2, device_context=False))
    engine.register_features({"plugin": FeatureSpec("tests.descriptor", outkey="d")})
    (plugin,) = engine.FEATURESPACE
    assert type(plugin) is Descriptor
    assert plugin.engine is engine
    with pytest.raises(ValueError):
        engine.register_feature(FeatureSpec("tests.descriptor", outkey="d"))
    assert [plugin] == engine.FEATURESPACE
    assert engine.FEATURENUMBER == 1
