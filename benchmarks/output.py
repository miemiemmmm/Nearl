"""Interleave output backends for the same seeded eight-channel pipeline.

Run with PYTHONPATH=. after building the CUDA and host extensions.
File paths check finite values before output. CUDA comparisons check after timing. Readback is outside timing.
"""

import argparse
import json
import logging
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import h5py
import numpy as np
from multichannel import PROPERTIES, BenchmarkFeaturizer, load

from nearl.features import DensityFlow
from nearl.io import HDF5Writer, MemoryWriter, NullWriter, TrajectoryLoader


def measure(args, mode, path):
    start = perf_counter()
    traj, centers = load(args.dusk, args.sites, True)
    params = dict(
        dimensions=args.dims,
        lengths=12.0,
        sigma=1.0,
        cutoff=3.0,
        padding=3.0,
        time_window=traj.n_frames,
    )
    if mode == "legacy":
        params["outfile"] = str(path)
        writer = None
    else:
        if mode in ("memory", "upload"):
            writer = MemoryWriter()
        elif mode == "direct":
            from nearl.io import DLPackWriter

            writer = DLPackWriter()
        elif mode == "null":
            writer = NullWriter()
        else:
            writer = HDF5Writer(
                path,
                batch_size=8 if mode == "batch8" else 32,
                preallocate=mode == "reserve",
                chunk_rows=8 if mode == "chunk8" else 1,
            )
        write = writer.write_batch

        def checked(batch):
            if not all(np.isfinite(v).all() for v in batch.arrays.values()):
                raise ValueError("Non-finite raw result")
            write(batch)

        if mode not in ("upload", "direct"):
            writer.write_batch = checked
    engine = BenchmarkFeaturizer(params, writer=writer)
    engine.register_features(
        [DensityFlow(weight_type=w, agg="mean", outkey=w) for w in PROPERTIES]
    )
    engine.register_focus(centers, "absolute")
    engine.register_trajloader(
        TrajectoryLoader([(traj,)], trajtype=lambda t, **kw: t, trajids=[traj.identity])
    )
    if mode in ("upload", "direct"):
        import torch

        batches = [
            {
                key: torch.as_tensor(value, device="cuda")
                for key, value in batch.arrays.items()
            }
            for batch in engine.iter_batches()
        ]
        torch.cuda.synchronize()
        row = dict(mode=mode, wall_s=perf_counter() - start)
        arrays = {
            key: np.concatenate([b[key].cpu().numpy() for b in batches])
            for key in PROPERTIES
        }
        if not all(
            np.isfinite(a).all() and a.shape == (len(centers),) + (args.dims,) * 3
            for a in arrays.values()
        ):
            raise ValueError("Invalid CUDA output")
        return row, arrays
    engine.run()
    row = dict(mode=mode, wall_s=perf_counter() - start)
    if path.exists():
        row["bytes"] = path.stat().st_size
        with h5py.File(path) as h:
            read = perf_counter()
            arrays = {k: h[k][:] for k in PROPERTIES}
            row["sequential_s"] = perf_counter() - read
            order = np.random.default_rng(42).permutation(len(centers))
            datasets = [h[k] for k in PROPERTIES]
            read = perf_counter()
            for i in order:
                for ds in datasets:
                    ds[i]
            row["random_s"] = perf_counter() - read
        path.unlink()
    elif mode == "memory":
        arrays = {k: writer[k] for k in PROPERTIES}
    elif mode == "null":
        return row, None
    else:
        raise ValueError("Missing HDF5 output")
    if any(
        v.shape != (len(centers), args.dims, args.dims, args.dims)
        for v in arrays.values()
    ):
        raise ValueError("Incomplete output")
    return row, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dusk", type=Path)
    parser.add_argument("--sites", type=int, default=80)
    parser.add_argument("--dims", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--torch",
        action="store_true",
        help="Compare streamed NumPy upload with direct CUDA output",
    )
    args = parser.parse_args()
    modes = ["legacy", "batch8", "batch32", "memory", "null", "reserve", "chunk8"]
    if args.torch:
        modes = ["upload", "direct"]
    if min(args.dims, args.sites, args.repeats) < 1:
        parser.error("Expected positive sizes and repeats")
    logging.getLogger("nearl").setLevel(logging.WARNING)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        reference = None
        for i in range(args.repeats + 1):
            shift = i % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                row, arrays = measure(args, mode, Path(tmp) / "sample.h5")
                if reference is None:
                    reference = arrays
                elif arrays is not None:
                    for key in PROPERTIES:
                        np.testing.assert_allclose(
                            arrays[key], reference[key], rtol=1e-6, atol=1e-6
                        )
                if i:
                    rows.append(row)
    summary = {m: median(r["wall_s"] for r in rows if r["mode"] == m) for m in modes}
    print(json.dumps(dict(args=vars(args), median_s=summary, rows=rows), default=str))


if __name__ == "__main__":
    main()
