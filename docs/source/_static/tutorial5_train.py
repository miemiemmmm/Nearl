"""Train a small 3D CNN on synthetic, aligned HDF5 channels."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
from torch import nn

from nearl.io import readdata


def read_batch(path, rows):
    channels = [readdata(path, name, rows) for name in ("ligand", "alanine")]
    grids = np.stack(channels, axis=1).astype(np.float32)
    labels = readdata(path, "label", rows).astype(np.int64)
    return torch.from_numpy(grids), torch.from_numpy(labels)


torch.manual_seed(7)
parser = argparse.ArgumentParser()
parser.add_argument(
    "--features", type=Path, help="Labeled two-row file from Tutorial 6"
)
args = parser.parse_args()
if args.features:
    size = 2
    x, y = read_batch(args.features, slice(None))
else:
    size = 8
    with TemporaryDirectory() as directory:
        path = Path(directory) / "toy.h5"
        # The class records which side of the center contains the second peak.
        with h5py.File(path, "w") as data:
            ligand = data.create_dataset("ligand", (8, 9, 9, 9), dtype="f4")
            alanine = data.create_dataset("alanine", (8, 9, 9, 9), dtype="f4")
            ligand[:, 4, 4, 4] = 1
            alanine[::2, 2, 4, 4] = 1
            alanine[1::2, 6, 4, 4] = 1
            data["label"] = np.arange(8) % 2

        x, y = read_batch(path, slice(0, 8))

assert x.shape == (size, 2, 9, 9, 9)
assert y.shape == (size,)
# This label rule is specific to the two teaching datasets.
assert torch.equal((x[:, 1, 6, 4, 4] > x[:, 1, 2, 4, 4]).long(), y)

model = nn.Sequential(
    nn.Conv3d(2, 4, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool3d(kernel_size=3),
    nn.Flatten(),
    nn.Linear(4 * 3 * 3 * 3, 2),
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()
model.train()
losses = []
for _ in range(10):
    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

assert losses[-1] < losses[0]
print("Training loss", losses[0], "->", losses[-1])
