"""Interleave direct, dynamic graph and optional power-of-two padded pipelines.

Run from the checkout with PYTHONPATH=. after building the CUDA extension.
Each mode uses the same process, consumer stream, inputs and HDF5 output path.
The first sample of each mode is a warm-up. Padding includes Python packing.
"""

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path
from statistics import median
from unittest.mock import patch

import multichannel
import numpy as np

from nearl import all_actions as cuda


def padded(xyz, weights, *args):
    """Round the atom axis up and repack every frame and channel."""
    frames, atoms, _ = xyz.shape
    if not atoms or (atoms & (atoms - 1)) == 0:
        return native(xyz, weights, *args)
    width = 1 << (atoms - 1).bit_length()
    coords = np.full((frames, width, 3), 99999, dtype=np.float32)
    columns = np.zeros((len(weights), frames, width), dtype=np.float32)
    coords[:, :atoms] = xyz
    columns[:, :, :atoms] = weights.reshape(len(weights), frames, atoms)
    return native(coords, columns.reshape(len(weights), -1), *args)


native = cuda._density_channels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dusk", type=Path)
    parser.add_argument("--dims", type=int, default=8)
    parser.add_argument("--sites", type=int, default=80)
    parser.add_argument("--channels", type=int, choices=[4, 8], default=8)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--padded", action="store_true")
    parser.add_argument("--repeats", type=int, default=12)
    parser.set_defaults(float64=True, pipeline=True)
    args = parser.parse_args()
    if args.mixed and args.channels != 8:
        parser.error("Use eight channels to batch the mixed workload")
    modes = ["direct", "graph"]
    if args.padded:
        modes.append("padded")
    if min(args.dims, args.sites, args.repeats) < 1 or args.repeats % len(modes):
        parser.error(
            "Use positive sizes and a repeat count divisible by the number of modes"
        )
    logging.getLogger("nearl").setLevel(logging.WARNING)
    rows = {name: [] for name in modes}
    os.environ.update(NEARL_SHARED_QUERY="1", NEARL_BATCH_DENSITY="1")
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.repeats + 1):
            order = i % len(modes)
            for name in modes[order:] + modes[:order]:
                os.environ["NEARL_CUDA_GRAPH"] = "0" if name == "direct" else "1"
                with patch.object(
                    cuda, "_density_channels", padded if name == "padded" else native
                ):
                    rows[name].append(
                        multichannel.measure(args, Path(tmp) / "sample.h5")
                    )
    medians = {
        k: median(r["pipeline_s"] for r in samples[1:]) for k, samples in rows.items()
    }
    print(
        json.dumps(dict(args=vars(args), median_s=medians, samples=rows), default=str)
    )


if __name__ == "__main__":
    main()
