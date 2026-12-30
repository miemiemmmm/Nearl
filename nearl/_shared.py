"""Fixed-focus query batching for compatible dynamic channels."""

import logging
import math
import os
from contextlib import closing
from types import BuiltinFunctionType, ModuleType

import numpy as np

from . import commands, features
from ._defaults import enabled
from .backends import _contract, _query_unchanged
from .features import _BUILTIN_QUERIES, _BUILTIN_RUNS
from .profiling import nvtx_range


def query_threads(producers=1):
    """Bound each producer's team by its share of the available CPUs."""
    value = os.getenv("NEARL_QUERY_THREADS", "auto")
    if value == "auto":
        value = "4"
    if value not in ("1", "2", "3", "4", "5", "6", "7", "8"):
        raise ValueError("NEARL_QUERY_THREADS must be auto or an integer from 1 to 8")
    if value == "1":
        return 1
    try:
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available = os.cpu_count() or 1
    return min(int(value), max(1, available // max(1, producers)))


class QueryTeam:
    """Lazy native team owned by a single CPU producer."""

    def __init__(self, producers=1):
        self.producers = producers
        self.limit = None
        self.workers = None

    def get(self, tasks):
        if self.limit is None:
            self.limit = query_threads(self.producers)
        count = min(self.limit, tasks)
        if count <= 1:
            return None
        if self.workers is None:
            self.workers = commands.host_actions._QueryWorkers(count)
            if self.workers.size < count:
                logging.getLogger(__name__).warning(
                    "Started %d of %d query threads", self.workers.size, count
                )
        return self.workers

    def close(self):
        if self.workers is not None:
            self.workers.close()


def _standard_crop():
    # A user can replace host bindings even before importing this module.
    if features.base.crop is not features.crop:
        return False
    for name in ("crop_mask", "batched_gather"):
        fn = vars(commands.host_actions).get(name)
        if not isinstance(fn, BuiltinFunctionType) or fn.__name__ != name:
            return False
    return True


def _private_coordinates(feat):
    cls = type(feat)
    if cls not in _BUILTIN_RUNS:
        return True
    if (
        "run" in vars(feat)
        or cls.run is not _BUILTIN_RUNS[cls]
        or getattr(feat._measure, "__func__", None) is not features._BUILTIN_MEASURE
    ):
        return True
    if cls is features.DensityFlow:
        name = "density_flow"
    elif cls is features.MarchingObservers:
        name = "marching_observer"
    else:
        name = "frame_voxelize"
    if getattr(commands, name) is not getattr(commands, "_" + name.upper()):
        return True
    if isinstance(commands.all_actions, commands._MissingExtension):
        return False
    if not isinstance(commands.all_actions, ModuleType):
        return True
    bindings = vars(commands.all_actions)
    return bindings.get(name) is not bindings.get("_native_" + name)


def _standard_query(feat):
    cls = type(feat)
    if cls in _BUILTIN_QUERIES:
        return True
    contract = _contract(cls)
    return (
        contract is not None and contract.spec.shared_query and _query_unchanged(feat)
    )


def _groups(features, top):
    if any(cls.query is not query for cls, query in _BUILTIN_QUERIES.items()):
        return {}
    groups = {}
    for i, feat in enumerate(features):
        if (
            not _standard_query(feat)
            or "query" in vars(feat)
            or feat.force_recache
            or feat.center is None
            or feat.lengths is None
            or feat.padding is None
            # The native gather converts residues to intp, even without byres.
            # Keep custom labels on the reference path to preserve equality.
            or not isinstance(feat.resids, np.ndarray)
            or feat.resids.shape != (top.n_atoms,)
            or not np.can_cast(feat.resids.dtype, np.intp, casting="safe")
            or (
                feat.selection is not None
                and (
                    not isinstance(feat.selected, np.ndarray)
                    or feat.selected.dtype != np.bool_
                    or feat.selected.shape != (top.n_atoms,)
                )
            )
            or np.shape(feat.cached_array) != (top.n_atoms,)
        ):
            return {}
        # The effective selection matters even for equal-length selections.
        key = (
            tuple(feat.dims),
            tuple(feat.lengths),
            tuple(feat.center),
            feat.spacing,
            feat.padding,
            feat.cutoff,
            feat.byres,
            feat.selected.tobytes() if feat.selection is not None else None,
            feat.resids.tobytes() if feat.byres else None,
            feat.MAX_ALLOWED_ATOMS,
            feat.DEFAULT_COORD,
        )
        groups.setdefault(key, []).append(i)
    return groups


def query_window(features, top, frames, centers, *, consumers=None, team=None):
    """Yield one row per focus in registration order. Preserve lazy fallback."""
    if team is None:
        with closing(QueryTeam()) as local:
            yield from query_window(
                features, top, frames, centers, consumers=consumers, team=local
            )
        return
    groups = _groups(features, top) if len(features) > 1 else {}
    if not any(len(group) > 1 for group in groups.values()):
        for focus in centers:
            yield _reference(features, top, frames, focus)
        return
    # Producer clones drop instance overrides. Check the actual consumers
    # and give custom run methods private writable coordinates.
    if consumers is None:
        consumers = features
    private = [i for i, feat in enumerate(consumers) if _private_coordinates(feat)]
    frames = np.ascontiguousarray(frames, dtype=np.float64)
    prepared = []
    all_atoms = None
    for group in groups.values():
        f = features[group[0]]
        half = f.spacing / 2
        offset = f.center - half - centers.astype(np.float32)
        boxes = np.stack(
            (-f.padding - half - offset, f.lengths + f.padding - half - offset, offset),
            axis=1,
        )
        columns = np.stack([features[i].cached_array for i in group]).astype(
            np.float32, copy=False
        )
        # DynamicFeature.query ignores cached masks without a selection.
        if f.selection is None:
            if all_atoms is None:
                all_atoms = np.ones(top.n_atoms, dtype=bool)
            selected = all_atoms
        else:
            selected = f.selected
        prepared.append((group, boxes, columns, selected))

    # Target 32 MiB or one large sample. Allow two index slots per
    # selected atom for vector growth, plus any private coordinate copies.
    size = sum(
        (
            (3 + len(g) + 3 * sum(i in private for i in g)) * 4
            + 2 * np.dtype(np.intp).itemsize
        )
        * min(top.n_atoms, features[g[0]].MAX_ALLOWED_ATOMS)
        * len(frames)
        for g in groups.values()
    )
    step = max(1, min(16, (32 << 20) // max(1, size)))
    workers = team.get(len(frames) * min(len(centers), step))
    for start in range(0, len(centers), step):
        rows = _batch(
            features, frames, prepared, start, min(step, len(centers) - start), workers
        )
        for row in rows:
            for i in private:
                coords, weights = row[i]
                row[i] = coords.copy(), weights
            yield row


def _batch(features, frames, prepared, start, step, workers):
    rows = [[None] * len(features) for _ in range(step)]
    for group, boxes, columns, selected in prepared:
        f = features[group[0]]
        with nvtx_range("query.observers", category="query"):
            batch = commands.host_actions.query_observers(
                frames,
                boxes[start : start + step],
                selected,
                f.resids,
                f.byres,
                columns,
                f.MAX_ALLOWED_ATOMS,
                f.DEFAULT_COORD,
                workers,
            )
        for row, (coords, weights, counts) in zip(rows, batch):
            for i, w in zip(group, weights):
                features[i]._warn_counts(counts)
                row[i] = coords, w.reshape(-1)
    return rows


def _reference(features, top, frames, focus):
    for feature in features:
        with nvtx_range("query", category="query"):
            pair = feature.query(top, frames, focus)
        yield pair


def window_rows(features, top, frames, centers, *, consumers=None, team=None):
    if (
        enabled("NEARL_SHARED_QUERY")
        and len(features) > 1
        and isinstance(commands.host_actions, ModuleType)
        and _standard_crop()
        and callable(vars(commands.host_actions).get("query_observers"))
        and callable(vars(commands.host_actions).get("_QueryWorkers"))
    ):
        yield from query_window(
            features, top, frames, centers, consumers=consumers, team=team
        )
    else:
        for focus in centers:
            yield _reference(features, top, frames, focus)


def can_batch_density(bundle):
    """Only queue a complete density sample when it can run as one command."""
    from .features import _BUILTIN_MEASURE, DensityFlow

    if not isinstance(commands.all_actions, ModuleType):
        return False
    bindings = vars(commands.all_actions)

    if (
        not 4 <= len(bundle) <= 8
        or commands.density_flow is not commands._DENSITY_FLOW
        or bindings.get("_native_density_flow") is None
        or bindings.get("density_flow") is not bindings["_native_density_flow"]
        or "_density_channels" not in bindings
    ):
        return False
    if any(type(f) is not DensityFlow for f, _ in bundle):
        return False
    first, (coords, _) = bundle[0]
    # Grid dimensions are tiny integer vectors. Convert to Python integers
    # once for exact comparison and an overflow-free allocation bound.
    if first.dims is None or first.dims.shape != (3,):
        return False
    dims = first.dims.tolist()
    if min(dims) <= 0:
        return False
    for f, (points, _) in bundle:
        if (
            coords is not points
            or getattr(f.run, "__func__", None) is not _BUILTIN_RUNS[DensityFlow]
            or getattr(f._measure, "__func__", None) is not _BUILTIN_MEASURE
            or f.sigma != first.sigma
            or f.agg != first.agg
            or f.spacing != first.spacing
            or f.cutoff != first.cutoff
            or f.dims is None
            or f.dims.tolist() != dims
        ):
            return False
    # Bound packed weights and outputs. The context retains its largest
    # allocations, and the writer queue may still own previous output grids.
    return len(bundle) * (coords.size // 3 + math.prod(dims)) * 4 <= (32 << 20)


def density_batch(bundle):
    """Compute a batch validated by the consumer immediately before dispatch."""
    first, (coords, _) = bundle[0]
    weights = np.stack([pair[1] for _, pair in bundle])
    grids = first._measure(
        commands.all_actions._density_channels,
        coords,
        weights,
        first.dims,
        float(first.spacing),
        float(first.cutoff),
        float(first.sigma),
        int(first.agg),
    )
    if np.isnan(grids).any():
        logging.getLogger(__name__).warning("Found NaN in density batch")
    return grids.reshape(len(bundle), *first.dims)
