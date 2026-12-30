"""Keep built-in dispatch policies separate from third-party registrations."""

from ._defaults import enabled
from ._shared import can_batch_density, density_batch
from .backends import _Operator
from .features import DensityFlow

_DENSITY = _Operator(
    density_batch,
    can_batch_density,
    4,
    8,
    "density.batch",
    prepare=can_batch_density,
    device=lambda output, pairs: output.density_into(pairs),
)


def builtin_operators():
    return {DensityFlow: _DENSITY} if enabled("NEARL_BATCH_DENSITY") else {}
