"""Public imports and historical pickle paths survive the package split."""

import pickle
from importlib import import_module

import pytest

from nearl import features


@pytest.mark.parametrize(
    "module, names",
    [
        (
            "atomic",
            "Mass Radius AtomicNumber Aromaticity Ring HBondDonor HBondAcceptor Selection HeavyAtom PartialCharge Backbone AtomType Electronegativity Hydrophobicity Hybridization",
        ),
        ("density", "DensityFlow"),
        ("observers", "MarchingObservers"),
        ("labels", "LabelAffinity LabelRMSD LabelIdentity LabelPCDT LabelStepping"),
    ],
)
def test_feature_paths(module, names):
    family = import_module("nearl.features." + module)
    for name in names.split():
        cls = getattr(features, name)
        assert getattr(family, name) is cls
        assert pickle.loads(f"cnearl.features\n{name}\n.".encode()) is cls
        assert features._BUILTIN_CACHES[cls] is cls.cache
