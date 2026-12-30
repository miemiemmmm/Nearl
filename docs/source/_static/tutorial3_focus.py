"""Inspect a moving site and a fixed point before running a feature."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytraj as pt

from nearl.featurizer import Featurizer

# Each frame shifts a two-atom ligand by one angstrom along x.
with TemporaryDirectory() as directory:
    pdb = Path(directory) / "ligand.pdb"
    pdb.write_text(
        "HETATM    1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  O1  LIG A   1       2.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    ligand = pt.load(str(pdb))

xyz = np.repeat(ligand.xyz, 4, axis=0)
xyz[:, :, 0] += np.arange(4)[:, None]
engine = Featurizer(dict(time_window=2, device_context=False))
engine.traj = pt.Trajectory(xyz=xyz, top=ligand.top)


def inspect_focus(points, mode):
    engine.register_focus(points, mode)
    if not engine.parse_focus():
        raise ValueError("Check that each mask selects at least one atom")
    return engine.FOCALPOINTS.copy()


expected = [[[1, 0, 0]], [[3, 0, 0]]]
by_mask = inspect_focus([":LIG"], "mask")
by_index = inspect_focus([[0, 1]], "index")
np.testing.assert_array_equal(by_mask, expected)
np.testing.assert_array_equal(by_index, expected)
print("Moving centers", by_mask[:, 0])

sites = np.array([[1, 0, 0], [3, 0, 0]], dtype=np.float32)
fixed = inspect_focus(sites, "absolute")
np.testing.assert_array_equal(fixed, [sites, sites])
print("Fixed centers", fixed)
