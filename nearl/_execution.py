"""Plan contiguous operations once per producer, preserving channel order."""

from itertools import groupby, islice
from typing import NamedTuple

from ._builtin_backends import builtin_operators
from .backends import _Operator, _query_unchanged, backends
from .profiling import nvtx_range


class _Batch(NamedTuple):
    operator: _Operator
    pairs: tuple


class ExecutionPlan:
    def __init__(self, features, registry=backends, *, producers=None):
        self.features = features
        self.producers = features if producers is None else producers
        self.ranges = []
        builtins = builtin_operators()
        operators = (builtins.get(type(f)) or registry.resolve(f) for f in features)
        start = 0
        for operator, group in groupby(operators):
            count = sum(1 for _ in group)
            if operator and count >= operator.minimum:
                # Single-channel operators run once per feature. Never split an
                # oversized multi-channel group across an implicit boundary.
                if operator.maximum == 1:
                    self.ranges.extend(
                        (i, i + 1, operator) for i in range(start, start + count)
                    )
                elif count <= operator.maximum:
                    self.ranges.append((start, start + count, operator))
            start += count

    def tasks(self, row):
        """Only explicit plugin operators may group lazily queried channels."""
        pairs = zip(self.features, row)
        index = 0
        for start, stop, operator in self.ranges:
            if operator.prepare is not None and not isinstance(row, list):
                continue
            yield from islice(pairs, start - index)
            if operator.prepare is not None:
                group = tuple(islice(pairs, stop - start))
                eligible = len(group) == stop - start and operator.prepare(group)
            else:
                # A worker's cache may install an instance query on its clone.
                # Check immediately before advancing each lazy query, even if
                # that query restores the original method before returning.
                eligible = True
                items = []
                for i, producer in enumerate(self.producers[start:stop], start):
                    eligible = (
                        eligible
                        and type(producer) is type(self.features[i])
                        and _query_unchanged(producer)
                    )
                    pair = next(pairs, None)
                    if pair is None:
                        break
                    items.append(pair)
                group = tuple(items)
            if len(group) != stop - start:
                raise ValueError("Missing query results for planned channels")
            if not eligible:
                yield from group
            else:
                yield _Batch(operator, group)
            index = stop
        yield from pairs


def _dispatch(operator, pairs, submit, device):
    if device is not None and operator.device is None:
        return False
    if not operator.compatible(pairs):
        return False
    if device is not None:
        return operator.device(device, pairs)
    with nvtx_range(operator.label, category="compute"):
        results = operator.compute(pairs)
    if len(results) != len(pairs):
        raise ValueError("Expected one operator result per channel")
    for (feature, _), result in zip(pairs, results):
        submit(feature, result)
    return True


def execute(item, submit, device=None):
    """Run a single task or an atomic multi-producer sample on the CUDA consumer."""
    for task in item if isinstance(item, list) else (item,):
        if isinstance(task, _Batch):
            if _dispatch(task.operator, task.pairs, submit, device):
                continue
            pairs = task.pairs
        else:
            pairs = (task,)
        for feature, queried in pairs:
            with nvtx_range("feature.run", category="compute"):
                if device is not None:
                    device.run_into(feature, queried)
                    continue
                result = feature.run(*queried)
            submit(feature, result)
