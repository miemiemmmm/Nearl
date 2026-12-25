"""Runtime switches for guarded execution paths."""

import os


def enabled(name):
    """Allow automatic dispatch unless disabled. Unknown values stay off."""
    return os.getenv(name, "auto") in ("auto", "1")
