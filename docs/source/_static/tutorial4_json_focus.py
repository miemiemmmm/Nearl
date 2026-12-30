"""Find one focus per structure even when atom order changes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nearl import utils
from nearl.featurizer import Featurizer
from nearl.io import Trajectory

ligand = (
    "HETATM    1  C1  LIG A   1       3.000   1.000   0.000  1.00  0.00           C\n"
)
other = (
    "HETATM    2  O   HOH A   2       7.000   1.000   0.000  1.00  0.00           O\n"
)

with TemporaryDirectory() as directory:
    root = Path(directory)
    a, b = root / "a.pdb", root / "b.pdb"
    a.write_text(ligand + other + "END\n")
    b.write_text(other + ligand + "END\n")
    trajectories = [
        Trajectory(str(a), identity="SiteA"),
        Trajectory(str(b), identity="SiteB"),
    ]

    # Convert the site definition into zero-based indices for each topology.
    mapping = {}
    for traj in trajectories:
        key = utils.get_pdbcode(traj.identity)
        indices = traj.top.select(":LIG").tolist()
        if not indices or key in mapping:
            raise ValueError(f"Empty selection or duplicate identity {key}")
        mapping[key] = indices

    assert mapping == {"sitea": [0], "siteb": [1]}
    path = root / "sites.json"
    path.write_text(json.dumps(mapping))

    engine = Featurizer(dict(time_window=1, device_context=False))
    engine.register_focus(str(path), "json")
    for traj in trajectories:
        engine.traj = traj
        engine.parse_focus()
        np.testing.assert_array_equal(engine.FOCALPOINTS, [[[3, 1, 0]]])
        print(traj.identity, engine.FOCALPOINTS[0, 0])
