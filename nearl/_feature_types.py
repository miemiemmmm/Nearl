"""Stable configuration IDs, also available without the native extensions.

The CUDA build checks these against the enums generated from src/constants.h.
"""

SUPPORTED_AGGREGATION = {
    "mean": 1,
    "standard_deviation": 2,
    "median": 3,
    "variance": 4,
    "max": 5,
    "min": 6,
    "information_entropy": 7,
    "drift": 8,
}


SUPPORTED_OBSERVATION = {
    "existence": 1,
    "direct_count": 2,
    "distinct_count": 3,
    "mean_distance": 11,
    "cumulative_weight": 12,
    "density": 13,
    "dispersion": 14,
    "eccentricity": 15,
    "radius_of_gyration": 16,
}
