"""Generate two aligned mass channels per single-frame PDB file."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from nearl import commands
from nearl.features import Mass
from nearl.featurizer import Featurizer
from nearl.io import HDF5Writer, TrajectoryLoader


class BinnedMass(Mass):
    """Deposit each atom into one bin on the CPU, without Gaussian smoothing."""

    def run(self, coords, weights):
        # Convert sample-centered coordinates to lower bin edges before flooring.
        return commands.discretize_coord(
            coords + self.spacing / 2, weights, self.dims, self.spacing
        )


parser = argparse.ArgumentParser()
parser.add_argument("--cuda", action="store_true", help="Use Gaussian Mass grids")
parser.add_argument(
    "--output", type=Path, help="Keep the labeled example in a new file"
)
args = parser.parse_args()
channel = Mass if args.cuda else BinnedMass

with TemporaryDirectory() as directory:
    root = Path(directory)
    paths = []
    for i, x in enumerate([-2.1, 2.1]):
        path = root / f"complex{i}.pdb"
        path.write_text(
            f"ATOM      1  CA  ALA A   1    {x:8.3f}   0.000   0.000  1.00  0.00           C\n"
            "HETATM    2  C1  LIG A   2       0.000   0.000   0.000  1.00  0.00           C\n"
            "END\n"
        )
        paths.append(path)

    loader = TrajectoryLoader([(str(path),) for path in paths])
    output = str(root / "features.h5")
    params = dict(
        dimensions=9,
        spacing=1,
        time_window=1,
        sigma=1,
        cutoff=3,
        producer_threads=1,
        device_context=args.cuda,
    )
    engine = Featurizer(params, writer=HDF5Writer(output, batch_size=2))
    engine.register_trajloader(loader)
    engine.register_focus([":LIG"], "mask")
    engine.register_feature(channel(selection=":LIG", outkey="ligand"))
    engine.register_feature(channel(selection=":ALA", outkey="alanine"))
    engine.run()

    with h5py.File(output, "r") as grids:
        for name, x_peaks in [("ligand", [4, 4]), ("alanine", [2, 6])]:
            rows = grids[name][:]
            assert rows.shape == (2, 9, 9, 9)
            assert np.isfinite(rows).all()
            for row, x_peak in zip(rows, x_peaks):
                assert np.unravel_index(row.argmax(), row.shape) == (x_peak, 4, 4)
                if not args.cuda:
                    np.testing.assert_allclose(row.sum(), 12.011)
            print(name, rows.shape)

    if args.output:
        # One producer, one frame and one site per file preserve input order.
        with h5py.File(output, "a") as grids:
            grids["label"] = [0, 1]  # Left, right
            grids["structure"] = [path.stem.encode() for path in paths]
        with open(output, "rb") as source, args.output.open("xb") as target:
            shutil.copyfileobj(source, target)
        print("Saved", args.output)
