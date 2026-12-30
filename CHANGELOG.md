# Changelog

## Unreleased

### Changed
- Retire the repository's CASF and MISATO lists, PDBBind tables and
  machine-specific research scripts. The original [data](https://github.com/miemiemmmm/Nearl/tree/v0.1.0/data)
  and [scripts](https://github.com/miemiemmmm/Nearl/tree/v0.1.0/scripts)
  remain available at v0.1.0. See the [pre-cleanup snapshot](https://github.com/miemiemmmm/Nearl/tree/51e1159a07f79f5ec0cd72b0d02464d1ca06f5fe/scripts)
  for later edits to the MISATO benchmark job.
- For indexed runs of `scripts/benchmark_dataset.py`, supply a local
  affinity CSV with `--baseline_map`. The previous relative path still
  works if you provide the file there. Paired trajectories need no table.

### Added
- Expose `ObservableType` and `AggregationType` in `nearl.all_actions` alongside integer IDs.

### Fixed
- Align voxel and observer axes with NumPy (x, y, z) on non-cubic grids.
  Regenerate non-cubic caches when upgrading. Cubic indexing is unchanged.
- Match CPU voxel sampling, boundary clipping and strict cutoff to CUDA.
- Center native auto-translation on the sampled lattice without modifying input coordinates.
- Validate grid shapes, weights and kernel parameters before dispatch.
- Reject unsupported observable and aggregation IDs with `ValueError` before CUDA work
  or access to a caller-provided DLPack output.
- Recompute `DensityFlow` and `MarchingObservers` windows longer than 512
  frames, including on cubic grids. Version 0.1.0 could reduce only the first
  512 frames. The full window now contributes up to 65,535 frames, subject
  to memory and indexing limits.

### Comparing results with 0.1.0

Regenerate non-cubic grids from coordinates. Reshaping cached arrays cannot
recover the corrected sampling. For cubic grids, check boundary clipping,
cutoff comparisons and automatic translation before combining datasets.

Keep the same topology, frame range, selections, focus points, channel order,
grid settings and charge source. Write to a fresh file with `producer_threads=1`
to preserve row order. Parallel producers can reorder rows, and HDF5 output
does not automatically store sample identifiers. For in-memory batches, match
`trajectory_ids`, `frame_indices` and `observer_indices` against a known order.

To isolate acceleration effects, repeat the comparison with
`NEARL_SHARED_QUERY=0`, `NEARL_BATCH_DENSITY=0`, `NEARL_NATIVE_CHEM=0`
and `NEARL_QUERY_THREADS=1`. The corrected grid definitions still apply.

## 0.1.0 — 2026-09-04

### Added
- `python -m nearl.valid_installation`, static and runtime checks of the
  compiled extension that work without a GPU (#4)
- `CUDA_CHECK` macros: a failed CUDA call now raises at the point of failure
  instead of returning a zero-filled grid (#4)
- `benchmarks/`: pytest-benchmark suite, host/device and per-property
  profiling scripts (#6)
- CI for unit tests, ruff/clang-format, nvcc cross-compilation
  (sm_80/86/90 x CUDA 12.6, 13.2) and the documentation build
- A dynamic-features guide with a runnable example, and a citation section
  in the README (#8)
- Remove AmberTools dependency and add a script to install pytraj `scripts/instant_pytraj.sh`

### Changed
- Van der Waals radii from Bondi (1964) to Alvarez (2013) (#5)
- OpenBabel perception happens once per trajectory and is memoised per
  property (#7)
- `traj_to_obmol` builds from the topology instead of a temporary PDB

### Fixed
- `backboneness` was inverted (#5)
- `cache_properties` read a nonexistent `utils.VDWRADII` and five stale
  feature attributes (#5)
- A time window above 512 frames warns instead of silently truncating (#5)
- `readme` pointed at a nonexistent `README.md`, so the built package
  carried an empty description (#8)
