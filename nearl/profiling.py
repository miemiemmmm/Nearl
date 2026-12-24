"""Set NEARL_NVTX=1 before importing Nearl to enable optional NVTX tracing."""

import contextlib
import os
from functools import lru_cache

DOMAIN = "nearl"

#: Colour per pipeline stage, so a timeline is readable without reading labels.
CATEGORY_COLORS = {
    "io": "orange",  # trajectory loading and HDF5 writing
    "cache": "red",  # per-trajectory atom property caching (RDKit/OpenBabel)
    "focus": "yellow",  # focal point parsing
    "query": "green",  # coordinate cropping/padding on the host
    "gpu": "blue",  # dispatch of and waiting for the CUDA actions
    "dump": "purple",  # HDF5 append
}

NVTX_AVAILABLE = False
if os.environ.get("NEARL_NVTX") == "1":
    try:
        import nvtx
    except ImportError:
        pass
    else:
        NVTX_AVAILABLE = nvtx.enabled()


class _NoRange(contextlib.nullcontext):
    def __call__(self, func):
        return func


_disabled = _NoRange()


@lru_cache(maxsize=128)
def annotate(message, category):
    """Reuse fixed labels across threads. NVTX manages a stack per thread."""
    if not NVTX_AVAILABLE:
        return _disabled
    return nvtx.annotate(
        message=message,
        category=category,
        color=CATEGORY_COLORS[category],
        domain=DOMAIN,
    )


# The same exception-safe annotation works as a decorator and a context manager.
nvtx_range = annotate
