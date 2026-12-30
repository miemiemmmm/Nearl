"""Generate one RF-Score-style contact vector per complete ten-frame window."""

import os
from pathlib import Path
from tempfile import mkdtemp

import h5py
import numpy as np
from scipy.spatial import KDTree

import nearl
from nearl.features import Feature
from nearl.featurizer import Featurizer
from nearl.io import TrajectoryLoader

# Rows are receptor elements C, N, O, S. Columns are C, N, O, F, P, S, Cl, Br, I.
RECEPTOR = (6, 7, 8, 16)
LIGAND = (6, 7, 8, 9, 15, 16, 17, 35, 53)


class RFScoreFeat(Feature):
    def __init__(self, ligand, cutoff, **kwargs):
        super().__init__(cutoff=cutoff, outshape=(None, 36), **kwargs)
        self.ligand = ligand

    def cache(self, trajectory):
        super().cache(trajectory)
        self.ligand_ids = trajectory.top.select(self.ligand)
        self.receptor_ids = np.setdiff1d(
            np.arange(trajectory.top.n_atoms), self.ligand_ids
        )

    def query(self, topology, frame_coords, focal_point):
        # The consumer needs both positions and elements from this trajectory.
        frame = frame_coords[0]
        return (
            frame[self.receptor_ids],
            frame[self.ligand_ids],
            self.atomic_numbers[self.receptor_ids],
            self.atomic_numbers[self.ligand_ids],
        )

    def run(self, receptor_xyz, ligand_xyz, receptor_z, ligand_z):
        tree = KDTree(receptor_xyz)
        neighbors = tree.query_ball_point(ligand_xyz, self.cutoff)
        counts = np.zeros((4, 9), dtype=np.int32)
        for element, indices in zip(ligand_z, neighbors):
            if element in LIGAND:
                for other in receptor_z[indices]:
                    if other in RECEPTOR:
                        counts[RECEPTOR.index(other), LIGAND.index(element)] += 1
        return counts.ravel()


if __name__ == "__main__":
    data = nearl.get_example_data(os.getenv("NEARL_EXAMPLE_DIR", "nearl_examples"))
    loader = TrajectoryLoader(data["MINI_TRAJSET"], mask="!:T3P")
    outfile = Path(mkdtemp(prefix="nearl-contacts-")) / "contacts.h5"
    engine = Featurizer({"time_window": 10, "outfile": str(outfile)})
    engine.register_feature(RFScoreFeat(":LIG", 5.5, outkey="contacts"))
    engine.register_trajloader(loader)
    engine.register_focus([":LIG"], "mask")
    engine.run()

    with h5py.File(outfile, "r") as hdf:
        contacts = hdf["contacts"][:]
        assert contacts.shape == (10, 36)
        assert np.all(contacts >= 0) and contacts.sum() > 0
        print(outfile, contacts.shape)
        print(contacts[0].reshape(4, 9))
