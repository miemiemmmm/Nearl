"""Count nonzero frame-atom weights per feature, excluding zero padding."""

import numpy as np
from _nearl_count import count

from nearl.backends import FeatureCapabilities, backends
from nearl.features import DynamicFeature


@FeatureCapabilities("cpu", "example.nonzero", shared_query=True)
class NonzeroWeights(DynamicFeature):
    def __init__(self, **options):
        options.setdefault("outshape", (None,))
        super().__init__(**options)

    def run(self, coords, weights):
        return np.int64(np.count_nonzero(weights))


def pack(batch):
    # Channels with different selections can have different lengths.
    return ([weights for _, (_, weights) in batch],)


backends.register_native("cpu", "example.nonzero", count, pack=pack, max_channels=8)
