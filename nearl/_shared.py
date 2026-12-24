"""Experimental fixed-focus query batching for built-in dynamic channels."""

import os

import numpy as np

from . import commands
from .features import _BUILTIN_QUERIES, _BUILTIN_RUNS
from .profiling import nvtx_range


def _groups(features, top):
    if any(cls.query is not query for cls, query in _BUILTIN_QUERIES.items()):
        return {}
    groups = {}
    for i, feat in enumerate(features):
        if (
            type(feat) not in _BUILTIN_QUERIES
            or "query" in vars(feat)
            or feat.force_recache
            or feat.center is None
            or feat.lengths is None
            or feat.padding is None
            or len(feat.resids) != top.n_atoms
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


def query_window(features, top, frames, centers, *, consumers=None):
    """Yield one row per focus in registration order. Preserve lazy fallback."""
    groups = _groups(features, top) if len(features) > 1 else {}
    if not any(len(group) > 1 for group in groups.values()):
        for focus in centers:
            yield _reference(features, top, frames, focus)
        return
    # Producer clones drop instance overrides. Check the actual consumers
    # and give custom run methods private writable coordinates.
    if consumers is None:
        consumers = features
    private = [
        i
        for i, feat in enumerate(consumers)
        if type(feat) in _BUILTIN_RUNS
        and ("run" in vars(feat) or type(feat).run is not _BUILTIN_RUNS[type(feat)])
    ]
    frames = np.ascontiguousarray(frames, dtype=np.float64)
    prepared = []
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
        prepared.append((group, boxes, columns))

    # Limit additional queued payload to roughly 32 MiB, or one large sample.
    size = sum(
        (3 + len(g))
        * min(top.n_atoms, features[g[0]].MAX_ALLOWED_ATOMS)
        * len(frames)
        * 4
        for g in groups.values()
    )
    step = max(1, min(16, (32 << 20) // max(1, size)))
    for start in range(0, len(centers), step):
        rows = _batch(
            features, frames, prepared, start, min(step, len(centers) - start)
        )
        for row in rows:
            for i in private:
                coords, weights = row[i]
                row[i] = coords.copy(), weights
            yield row


def _batch(features, frames, prepared, start, step):
    rows = [[None] * len(features) for _ in range(step)]
    for group, boxes, columns in prepared:
        f = features[group[0]]
        with nvtx_range("query.observers", category="query"):
            batch = commands.host_actions.query_observers(
                frames,
                boxes[start : start + step],
                f.selected,
                f.resids,
                f.byres,
                columns,
                f.MAX_ALLOWED_ATOMS,
                f.DEFAULT_COORD,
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


def window_rows(features, top, frames, centers, *, consumers=None):
    if os.getenv("NEARL_SHARED_QUERY") == "1":
        yield from query_window(features, top, frames, centers, consumers=consumers)
    else:
        for focus in centers:
            yield _reference(features, top, frames, focus)
