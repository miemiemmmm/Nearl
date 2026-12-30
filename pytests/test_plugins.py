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


def test_discovery_is_explicit_and_idempotent(monkeypatch):
    from importlib import metadata

    calls = []

    class Point:
        name = "example.mass"
        value = "demo:Mass"

        def load(self):
            calls.append(self.name)
            return features.Mass

    class Catalog:
        def select(self, *, group):
            assert group == "nearl.features"
            return [Point()]

    monkeypatch.setattr(metadata, "entry_points", Catalog)
    registry = FeatureRegistry()
    with pytest.raises(KeyError):
        registry.resolve("example.mass")
    assert calls == []
    assert registry.discover() == ("example.mass",)
    assert registry.resolve("example.mass") is features.Mass
    assert registry.discover() == ("example.mass",)
    with pytest.raises(KeyError):
        FeatureSpec("example.mass").resolve()


def _catalog(points, modern):
    from types import SimpleNamespace

    if modern:
        return SimpleNamespace(
            select=lambda *, group: points if group == "nearl.features" else []
        )
    return {"nearl.features": points}


@pytest.mark.parametrize("modern", [True, False])
def test_discovery_rejects_conflicts_before_loading(monkeypatch, modern):
    from importlib import metadata
    from types import SimpleNamespace

    def load():
        pytest.fail("conflicting entry points should not be imported")

    point = SimpleNamespace(name="duplicate", value="demo:First", load=load)
    other = SimpleNamespace(name="duplicate", value="demo:Second", load=load)
    monkeypatch.setattr(
        metadata, "entry_points", lambda: _catalog([point, other], modern)
    )
    with pytest.raises(ValueError, match="duplicate"):
        FeatureRegistry().discover()


def test_failed_discovery_does_not_publish_partial_classes(monkeypatch):
    from importlib import metadata
    from types import SimpleNamespace

    points = [
        SimpleNamespace(name="first", value="demo:First", load=lambda: features.Mass),
        SimpleNamespace(name="invalid", value="demo:Invalid", load=lambda: object),
    ]
    monkeypatch.setattr(metadata, "entry_points", lambda: {"nearl.features": points})
    registry = FeatureRegistry()
    with pytest.raises(TypeError):
        registry.discover()
    with pytest.raises(KeyError):
        registry.resolve("first")


@pytest.mark.parametrize("modern", [True, False])
def test_discovery_repeated_metadata(monkeypatch, modern):
    from importlib import metadata
    from types import SimpleNamespace

    loads = []

    def load():
        loads.append("mass")
        return features.Mass

    points = [
        SimpleNamespace(name="mass", value="demo:Mass", load=load) for _ in range(2)
    ]
    monkeypatch.setattr(metadata, "entry_points", lambda: _catalog(points, modern))
    assert FeatureRegistry().discover() == ("mass",)
    assert loads == ["mass"]
