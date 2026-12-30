"""Opt-in execution contracts, independent of GPU availability."""

import pytest

from nearl._execution import ExecutionPlan, execute
from nearl.backends import BackendRegistry, FeatureCapabilities
from nearl.features import Feature


def _run(plan, row, device=None):
    outputs = []
    execute(list(plan.tasks(row)), lambda f, result: outputs.append(result), device)
    return outputs


class Plain(Feature):
    def run(self, value):
        return value


def test_backend_contract_and_order():
    registry = BackendRegistry()
    calls = []

    @registry.register("cpu", "test", min_channels=2, max_channels=3)
    def compute(batch):
        calls.append(len(batch))
        return [v for _, (v,) in batch]

    @FeatureCapabilities("cpu", "test")
    class Custom(Plain):
        pass

    class Child(Custom):
        pass

    channels = [Custom(), Custom(), Child(), Custom(), Custom(), Custom()]
    plan = ExecutionPlan(channels, registry)
    assert _run(plan, ((i,) for i in range(6))) == list(range(6))
    assert calls == [2, 3]
    assert _run(ExecutionPlan(channels, BackendRegistry()), [(1,)] * 6) == [1] * 6
    assert _run(ExecutionPlan([Custom()] * 4, registry), [(1,)] * 4) == [1] * 4
    assert calls == [2, 3]
    with pytest.raises(ValueError, match="registered"):
        registry.register("cpu", "test")(compute)
    with pytest.raises(ValueError):
        registry.register("cpu", "invalid", min_channels=0)(compute)


def test_late_override_and_incompatible_batch(monkeypatch):
    registry = BackendRegistry()

    @registry.register("cpu", "test", compatible=lambda batch: batch[0][1][0] > 0)
    def compute(batch):
        pytest.fail("incompatible batch")

    @FeatureCapabilities("cpu", "test")
    class Custom(Plain):
        pass

    channel = Custom()
    plan = ExecutionPlan([channel], registry)
    assert _run(plan, [(-1,)]) == [-1]
    tasks = list(plan.tasks([(3,)]))
    monkeypatch.setattr(channel, "run", lambda v: v + 1)
    results = []
    execute(tasks, lambda f, result: results.append(result))
    assert results == [4]


def test_batch_cardinality_is_checked_before_submission():
    registry = BackendRegistry()

    @registry.register("cpu", "test", max_channels=2)
    def compute(batch):
        return [1]

    @FeatureCapabilities("cpu", "test")
    class Custom(Plain):
        pass

    plan = ExecutionPlan([Custom(), Custom()], registry)
    with pytest.raises(ValueError, match="channel"):
        execute(list(plan.tasks([(1,), (2,)])), lambda *_: pytest.fail("partial write"))


def test_invalid_capability_contract():
    from nearl.features import DynamicFeature

    class Custom(DynamicFeature):
        def query(self, *args):
            raise RuntimeError

    with pytest.raises(TypeError, match="dynamic query"):
        FeatureCapabilities(shared_query=True)(Custom)
    with pytest.raises(ValueError):
        FeatureCapabilities("cpu")


@pytest.mark.parametrize("method", ["query", "run"])
def test_operator_rechecks_delegated_methods(monkeypatch, method):
    registry = BackendRegistry()

    class Base(Plain):
        def query(self):
            return (4,)

    @FeatureCapabilities("cpu", "test.delegated")
    class Descriptor(Base):
        def query(self):
            return super().query()

        def run(self, value):
            return super().run(value)

    @registry.register("cpu", "test.delegated")
    def compute(batch):
        pytest.fail("delegated hook was replaced")

    feature = Descriptor()
    plan = ExecutionPlan([feature], registry)
    if method == "query":
        monkeypatch.setattr(Base, "query", lambda self: (14,))
    tasks = list(plan.tasks([feature.query()]))
    if method == "run":
        monkeypatch.setattr(Base, "run", lambda self, v: v + 10)
    outputs = []
    execute(tasks, lambda f, result: outputs.append(result))
    assert outputs == [14]


def test_query_override_that_restores_itself():
    registry = BackendRegistry()

    @FeatureCapabilities("cpu", "test.once")
    class Descriptor(Plain):
        def query(self):
            return (1,)

    @registry.register("cpu", "test.once")
    def compute(batch):
        pytest.fail("the producer override ran")

    feature = Descriptor()

    def override():
        del feature.query
        return (3,)

    feature.query = override
    plan = ExecutionPlan([feature], registry)
    assert _run(plan, (f.query() for f in [feature])) == [3]


def test_single_channel_operator_and_device_fallback():
    registry = BackendRegistry()
    calls = []

    @FeatureCapabilities("cpu", "test.single")
    class Single(Plain):
        pass

    @registry.register("cpu", "test.single")
    def compute(batch):
        calls.append(len(batch))
        return [batch[0][1][0]]

    class Device:
        def run_into(self, feature, queried):
            calls.append(feature.run(*queried))

    plan = ExecutionPlan([Single(), Single()], registry)
    assert _run(plan, [(2,), (3,)]) == [2, 3]
    assert _run(plan, [(2,), (3,)], Device()) == []
    assert calls == [1, 1, 2, 3]


def test_native_operator_adapter():
    import numpy as np

    registry = BackendRegistry()

    @FeatureCapabilities("cpu", "test.square")
    class Square(Plain):
        def run(self, value):
            return value**2

    def pack(batch):
        return (np.asarray([value for _, (value,) in batch]),)

    registry.register_native("cpu", "test.square", np.square, pack=pack, max_channels=4)
    plan = ExecutionPlan([Square(), Square()], registry)
    assert _run(plan, [(2,), (3,)]) == [4, 9]


def test_native_operator_failure_never_retries():
    registry = BackendRegistry()

    @FeatureCapabilities("cuda", "test.raises")
    class Custom(Plain):
        pass

    def kernel(*args):
        raise RuntimeError("native failure")

    registry.register_native("cuda", "test.raises", kernel, pack=lambda batch: ())
    with pytest.raises(RuntimeError, match="native failure"):
        _run(ExecutionPlan([Custom()], registry), [(1,)])


def test_registered_cuda_extension():
    import numpy as np

    cuda = pytest.importorskip("nearl.all_actions")
    try:
        cuda.init_context()
    except RuntimeError as err:
        pytest.skip(f"No CUDA device: {err}")

    registry = BackendRegistry()

    @FeatureCapabilities("cuda", "test.mean")
    class Mean(Plain):
        def run(self, value):
            return value.mean()

    def pack(batch):
        # One frame series per column of the native aggregation matrix.
        return np.column_stack([col for _, (col,) in batch]), 1

    registry.register_native(
        "cuda", "test.mean", cuda.aggregate, pack=pack, max_channels=4
    )
    try:
        plan = ExecutionPlan([Mean(), Mean()], registry)
        inputs = [(np.arange(5, dtype=np.float32),), (np.ones(5, np.float32),)]
        np.testing.assert_array_equal(_run(plan, inputs), [2, 1])
    finally:
        cuda.finalize_context()
