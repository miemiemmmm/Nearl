"""Check four CUDA density channels with HDF5, NumPy and optional PyTorch."""

import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from nearl.features import DensityFlow
from nearl.featurizer import Featurizer
from nearl.io import DLPackWriter, HDF5Writer, MemoryWriter, TrajectoryLoader

WEIGHTS = {"mass": 12.011, "atomic_number": 6, "uniformed": 1, "radius": 1.77}


def pipeline(paths, writer):
    params = dict(
        dimensions=9, spacing=1, time_window=1, sigma=1, cutoff=1.1, producer_threads=1
    )
    engine = Featurizer(params, writer=writer)
    engine.register_trajloader(TrajectoryLoader([(str(p),) for p in paths]))
    engine.register_focus([":LIG"], "mask")
    for name in WEIGHTS:
        engine.register_feature(DensityFlow(weight_type=name, agg="mean", outkey=name))
    return engine


def check(rows, weight):
    # The cutoff includes exactly the center and six face neighbors.
    distance2 = np.sum((np.indices((9, 9, 9)) - 4) ** 2, axis=0)
    kernel = np.where(distance2 <= 1, np.exp(-0.5 * distance2), 0)
    expected = weight * kernel / kernel.sum()
    np.testing.assert_allclose(rows, np.broadcast_to(expected, rows.shape), rtol=1e-6)


def stream(paths, writer):
    seen = []
    with closing(pipeline(paths, writer).iter_batches()) as batches:
        for batch in batches:
            seen.extend(batch.trajectory_ids.tolist())
            for key, weight in WEIGHTS.items():
                rows = batch[key]
                if isinstance(writer, DLPackWriter):
                    assert rows.is_cuda
                    rows = rows.cpu().numpy()  # Read back only for the reference check.
                assert rows.shape == (len(batch.trajectory_ids), 9, 9, 9)
                check(rows, weight)
    assert seen == list(range(len(paths)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        paths = [root / f"carbon{i}.pdb" for i in range(3)]
        for path in paths:
            path.write_text(
                "HETATM    1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00           C\n"
                "END\n"
            )
        output = root / "grids.h5"
        pipeline(paths, HDF5Writer(str(output), batch_size=2)).run()
        with h5py.File(output, "r") as grids:
            for name, weight in WEIGHTS.items():
                assert grids[name].shape == (3, 9, 9, 9)
                check(grids[name][:], weight)
        stream(paths, MemoryWriter(batch_size=2))
        if args.torch:
            stream(paths, DLPackWriter(batch_size=2))
        print("All requested outputs matched the NumPy reference.")


if __name__ == "__main__":
    main()
