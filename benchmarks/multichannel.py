"""Measure fixed-focus feature channels with identical host and CUDA inputs.

Run from the checkout with PYTHONPATH=. and the local extensions built.
The default host probe includes a cold cache pass, a second warm cache pass,
and one timed query pass. Use --pipeline for a separate Featurizer.run() to
uncompressed HDF5 including loading and configuration. Each repetition gets
new trajectory objects. Pipeline timing includes a finite-value scan on the
writer thread before each dump. The HDF5 readback runs outside timing.
Filesystem caches are not flushed. Inputs retain
their original dtype by default. Also run --float64 to model pytraj's native
coordinate buffers without implicit casts in the query. On revisions with
shared queries, set NEARL_SHARED_QUERY=0 to opt out for both modes. Examples:

    python benchmarks/multichannel.py --channels 8 --output host.json
    python benchmarks/multichannel.py --dusk /path/to/system --pipeline
    NEARL_NVTX=1 nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
        -o channels python benchmarks/multichannel.py --pipeline --repeats 1
    nsys stats --report nvtx_pushpop_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum channels.nsys-rep

Profile separately from throughput measurements. Traces include the discarded
warm-up. Do not add overlapping NVTX ranges or infer kernel time from run().
"""

import argparse
import contextlib
import hashlib
import json
import logging
import os
import platform
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter as clock
from types import SimpleNamespace

import h5py
import numpy as np
import pytraj as pt

from nearl import host_actions
from nearl.features import DensityFlow, Feature, MarchingObservers
from nearl.featurizer import Featurizer
from nearl.io import TrajectoryLoader
from nearl.profiling import annotate

PROPERTIES = (
    "mass",
    "radius",
    "hydrophobicity",
    "aromaticity",
    "ring",
    "hybridization",
    "hbond_donor",
    "hbond_acceptor",
)


def synthetic():
    """A lattice of phenol-like rings with seeded coordinate perturbations."""
    rng = np.random.default_rng(42)
    origins = np.indices((6, 6, 6)).reshape(3, -1).T * 7
    angles = np.arange(6) * np.pi / 3
    ring = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(6))) * 1.4
    unit = np.vstack((ring, [2.76, 0, 0], [3.1, 0.9, 0]))
    base = (origins[:, None] + unit).reshape(-1, 3)
    xyz = base + rng.normal(0, 0.035, size=(33, *base.shape))
    atoms = []
    bonds = []
    for r in range(len(origins)):
        start = len(atoms)
        for z in (6, 6, 6, 6, 6, 6, 8, 1):
            atoms.append(SimpleNamespace(index=len(atoms), resid=r, atomic_number=z))
        edges = [(i, (i + 1) % 6) for i in range(6)] + [(0, 6), (6, 7)]
        bonds.extend(SimpleNamespace(indices=(start + i, start + j)) for i, j in edges)
    top = SimpleNamespace(n_atoms=len(atoms), atoms=atoms, bonds=bonds)
    sites = 8 * rng.choice(len(origins), size=80, replace=False)
    return top, xyz.astype(np.float32), sites


@annotate("benchmark.load", category="io")
def load(dusk, limit, float64=False):
    if dusk:
        top = pt.load_topology(str(dusk / "top.prmtop"))
        with (
            np.load(dusk / "target.npz") as target,
            np.load(dusk / "static.npz") as static,
        ):
            xyz = target["xyz"]
            sites = static["ca"][static["idx"]]
    else:
        top, xyz, sites = synthetic()
    if xyz.shape != (len(xyz), top.n_atoms, 3) or not len(sites):
        raise ValueError(
            "Expected frames matched to the topology and at least one site"
        )
    if float64:
        xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    name = str(dusk or "synthetic")
    traj = SimpleNamespace(
        identity=name,
        traj_file=name,
        top_file=name,
        xyz=xyz,
        top=top,
        n_frames=len(xyz),
        n_atoms=top.n_atoms,
    )
    return traj, xyz[0, sites[:limit]].astype(np.float32)


def query(features, traj, centers):
    try:
        from nearl._shared import window_rows
    except ModuleNotFoundError as exc:
        # Keep the host probe usable on revisions predating shared queries.
        if exc.name != "nearl._shared":
            raise
    else:
        for row in window_rows(features, traj.top, traj.xyz, centers):
            for _ in row:
                pass  # Singletons may fall back to lazy generators.
        return
    for center in centers:
        for feature in features:
            feature.query(traj.top, traj.xyz, center)


class BenchmarkFeaturizer(Featurizer):
    def _dump_result(self, feature, result):
        # Feature.dump replaces NaNs with zeros. Check the original grid on
        # the writer thread while it still owns the unmodified result.
        if not np.isfinite(result).all():
            raise ValueError(f"Non-finite grid for {feature.outkey} before HDF5")
        super()._dump_result(feature, result)


def measure(args, outfile):
    Feature._topology_cache.clear()
    start = clock()
    traj, centers = load(args.dusk, args.sites, getattr(args, "float64", False))
    row = {"load_s": clock() - start}
    engine = BenchmarkFeaturizer(
        dict(
            dimensions=args.dims,
            lengths=12.0,
            sigma=1.0,
            cutoff=3.0,
            padding=3.0,
            time_window=traj.n_frames,
            **({"outfile": str(outfile)} if args.pipeline else {}),
        )
    )
    features = [
        DensityFlow(weight_type=w, agg="mean", outkey=w, hdf_compress_level=0)
        for w in PROPERTIES[: args.channels]
    ]
    if getattr(args, "mixed", False):
        key = features[-1].outkey
        features[-1] = MarchingObservers(
            weight_type=key,
            obs="cumulative_weight",
            agg="mean",
            outkey=key,
            hdf_compress_level=0,
        )
    engine.register_features(features)
    if args.pipeline:
        engine.register_focus(centers, "absolute")
        engine.register_trajloader(
            TrajectoryLoader(
                [(traj,)], trajtype=lambda t, **kw: t, trajids=[traj.identity]
            )
        )
        engine.run()
        row["pipeline_s"] = elapsed = clock() - start
        row["output_bytes"] = outfile.stat().st_size
        with h5py.File(outfile, "r") as data:
            for feature in features:
                ds = data[feature.outkey]
                if ds.shape != (
                    len(centers),
                    args.dims,
                    args.dims,
                    args.dims,
                ) or not all(np.isfinite(grid).all() for grid in ds):
                    raise ValueError(f"Invalid grid output for {feature.outkey}")
        outfile.unlink()
    else:
        for label in ("cold_cache_s", "warm_cache_s"):
            tick = clock()
            with getattr(Feature, "_cache_scope", contextlib.nullcontext)():
                for feature in features:
                    feature.cache(traj)
            row[label] = clock() - tick
        tick = clock()
        query(features, traj, centers)
        row["query_s"] = elapsed = clock() - tick
    row.update(
        coordinate_dtype=str(traj.xyz.dtype),
        atoms=traj.n_atoms,
        frames=traj.n_frames,
        observers=len(centers),
        observers_per_s=len(centers) / elapsed,
        observer_frames_per_s=len(centers) * traj.n_frames / elapsed,
    )
    return row


def command(*args):
    try:
        return subprocess.check_output(
            args, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    logging.getLogger("nearl").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dusk",
        type=Path,
        help="directory with top.prmtop, target.npz (xyz) and static.npz (ca, idx)",
    )
    parser.add_argument("--channels", type=int, choices=[1, 2, 4, 8], default=8)
    parser.add_argument("--dims", type=int, default=8)
    parser.add_argument("--sites", type=int, help="limit the number of fixed observers")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--pipeline", action="store_true")
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Replace the last density channel with a cumulative-weight observer (use 8 channels for batching)",
    )
    parser.add_argument(
        "--float64",
        action="store_true",
        help="use contiguous float64 coordinates as in pytraj",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.dims, args.repeats, args.sites if args.sites is not None else 1) < 1:
        parser.error("dimensions, repeats and sites must be positive")
    if args.mixed and args.channels < 2:
        parser.error("--mixed requires at least two channels")
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error(f"Choose a fresh output path. Refusing to overwrite {args.output}")
    if os.getenv("NEARL_SHARED_QUERY") == "1":
        try:
            from nearl._shared import window_rows  # noqa: F401
        except ImportError:
            parser.error(
                "NEARL_SHARED_QUERY=1 requires a checkout with shared query support"
            )
    modules = [host_actions]
    if args.pipeline:
        from nearl import all_actions

        modules.append(all_actions)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        measure(args, root / "warmup.h5")
        rows = [measure(args, root / "sample.h5") for _ in range(args.repeats)]
    summary = {}
    for key in rows[0]:
        if key == "coordinate_dtype":
            continue
        values = [r[key] for r in rows]
        midpoint = median(values)
        summary[key] = dict(
            median=midpoint, mad=median(abs(v - midpoint) for v in values)
        )
    report = dict(
        args=vars(args),
        channels=PROPERTIES[: args.channels],
        coordinate_dtype=rows[0]["coordinate_dtype"],
        samples=rows,
        summary=summary,
        throughput_basis="pipeline_s" if args.pipeline else "query_s",
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        cpu=command("lscpu"),
        gpu=command(
            "nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"
        ),
        cuda=command("nvcc", "--version"),
        compiler=command("c++", "--version"),
        tempdir=tempfile.gettempdir(),
        filesystem=command("stat", "-f", "-c", "%T", tempfile.gettempdir()),
        env={
            k: os.getenv(k)
            for k in (
                "NEARL_NATIVE_CHEM",
                "NEARL_NVTX",
                "NEARL_SHARED_QUERY",
                "NEARL_QUERY_THREADS",
                "NEARL_BATCH_DENSITY",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
        commit=command("git", "rev-parse", "HEAD"),
        tracked_changes=command("git", "status", "--porcelain", "--untracked-files=no"),
        extensions={
            m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in modules
        },
    )
    result = json.dumps(report, indent=2, default=str)
    if args.output:
        with args.output.open("x") as stream:
            print(result, file=stream)
    else:
        print(result)


if __name__ == "__main__":
    main()
