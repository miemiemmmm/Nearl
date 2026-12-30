"""Run in isolated mode after installing Nearl and the example wheel."""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import _nearl_count
import h5py
import numpy as np

from nearl.featurizer import Featurizer
from nearl.io.trajloader import TrajectoryLoader
from nearl.plugins import FeatureSpec, discover_features


class Trajectory:
    def __init__(self, traj_file, top_file, **kwargs):
        self.identity = self.traj_file = traj_file
        self.top_file = top_file
        self.xyz = np.zeros((2, 2, 3), dtype=np.float64)
        self.n_frames, self.n_atoms = self.xyz.shape[:2]
        atoms = [SimpleNamespace(index=i, resid=i, atomic_number=6) for i in range(2)]
        self.top = SimpleNamespace(n_atoms=2, atoms=atoms)


assert "nearl_example_count" not in sys.modules
with patch("_nearl_count.count", wraps=_nearl_count.count) as native:
    assert "example.nonzero" in discover_features()
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "counts.h5")
        engine = Featurizer(
            dict(
                dimensions=8,
                spacing=1,
                cutoff=2,
                time_window=2,
                device_context=False,
                outfile=path,
            )
        )
        engine.register_features(
            [
                FeatureSpec(
                    "example.nonzero", weight_type="atomic_number", outkey="all"
                ),
                FeatureSpec(
                    "example.nonzero",
                    weight_type="atomic_number",
                    selection=[0],
                    outkey="first",
                ),
            ]
        )
        engine.register_focus(
            np.array([[0, 0, 0], [100, 100, 100]], np.float32), "absolute"
        )
        engine.register_trajloader(
            TrajectoryLoader([("a", "a")], trajtype=Trajectory, trajids=["a"])
        )
        engine.run()
        assert native.call_count == 2
        with h5py.File(path) as output:
            np.testing.assert_array_equal(output["all"][:], [4, 0])
            np.testing.assert_array_equal(output["first"][:], [2, 0])
