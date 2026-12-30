"""Load HDF5 coordinates and a separate topology, with an offline test case."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pytraj as pt

from nearl.io import Trajectory, TrajectoryLoader


class H5Trajectory(Trajectory):
    def __init__(self, code, directory, topology_file, **options):
        top = pt.load_topology(str(topology_file))
        # The coordinate file has already omitted these residues.
        names = {res.name for res in top.residues}
        for name in ("WAT", "Cl-", "Na+"):
            if name in names:
                top.strip(":" + name)

        with h5py.File(Path(directory) / "MD.hdf5", "r") as hdf:
            source = hdf[f"{code.upper()}/trajectory_coordinates"]
            if source.shape[1:] != (top.n_atoms, 3):
                raise ValueError("Check topology and coordinate atom counts")
            if options.get("stride") is not None:
                xyz = source[:: options["stride"]]
            elif options.get("frame_indices") is not None:
                xyz = source[options["frame_indices"]]
            else:
                xyz = source[:]

        frames = pt.Trajectory(xyz=xyz, top=top)
        if options.get("superpose"):
            pt.superpose(frames, mask="@CA")
        super().__init__(
            frames,
            mask=options.get("mask"),
            identity=options.get("identity") or code.lower(),
        )


def check_loader():
    # Build a two-atom topology and four frames without downloading a dataset.
    with TemporaryDirectory() as tmp:
        pdb = Path(tmp) / "demo.pdb"
        pdb.write_text(
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
            "HETATM    2  O1  MOL B   2       3.000   0.000   0.000  1.00  0.00           O\n"
            "END\n"
        )
        xyz = np.zeros((4, 2, 3), dtype=np.float64)
        xyz[:, 1, 0] = [3, 4, 5, 6]
        with h5py.File(Path(tmp) / "MD.hdf5", "w") as hdf:
            hdf["DEMO/trajectory_coordinates"] = xyz

        loader = TrajectoryLoader(
            [("demo", tmp, pdb)], trajtype=H5Trajectory, stride=2, mask=":MOL"
        )
        traj = next(iter(loader))
        assert traj.identity == "demo" and traj.top.n_atoms == 1
        np.testing.assert_array_equal(traj.xyz, xyz[::2, 1:, :])
        print(traj.identity, traj.xyz.shape)


def load_misato(directory, codes):
    inputs = []
    for code in codes:
        folder = directory / "parameter_restart_files_MD" / code.lower()
        inputs.append((code, directory, folder / "production.top.gz"))
    return TrajectoryLoader(inputs, trajtype=H5Trajectory, superpose=True)


def voxelize(loader):
    from tempfile import mkdtemp

    from nearl.features import Mass
    from nearl.featurizer import Featurizer

    outfile = Path(mkdtemp(prefix="nearl-misato-")) / "mass.h5"
    engine = Featurizer(
        {"dimensions": 32, "lengths": 20, "time_window": 10, "outfile": str(outfile)}
    )
    engine.register_trajloader(loader)
    engine.register_focus([":MOL"], "mask")
    engine.register_feature(
        Mass(selection="!:MOL", outkey="mass", cutoff=2.5, sigma=1.0)
    )
    engine.run()
    with h5py.File(outfile, "r") as hdf:
        print(outfile, hdf["mass"].shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--misato", type=Path)
    parser.add_argument("codes", nargs="*")
    parser.add_argument("--voxelize", action="store_true")
    args = parser.parse_args()
    if args.misato is None and not args.codes and not args.voxelize:
        check_loader()
    elif args.misato is not None and args.codes:
        loader = load_misato(args.misato, args.codes)
        if args.voxelize:
            voxelize(loader)
        else:
            for trajectory in loader:
                print(trajectory.identity, trajectory.xyz.shape)
    else:
        parser.error("Pass --misato DIRECTORY with one or more PDB codes")
