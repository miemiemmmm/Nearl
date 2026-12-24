// Created by: Yang Zhang
// Description: Constants used in the program

#ifndef CONSTANTS_INCLUDED
#define CONSTANTS_INCLUDED

// Miscellaneous Constants
#define BLOCK_SIZE 256
#define DEFAULT_COORD_PLACEHOLDER 99999.0f
#define DEFAULT_PLACEHOLDER 99999.0f
// Frames map to blockIdx.y, so the launch grid caps the slice length. This is
// a CUDA hardware limit, not a buffer size: nothing on the device holds a
// per-frame array any more.
#define MAX_FRAME_NUMBER 65535
#define DISTINCT_LIMIT 1000

// MATH
#define SQRT_2_PI 2.5066282746310002f
#define INFORMATION_ENTROPY_BINS 16

// Stable IDs used in saved feature configurations. Each list drives the
// native enum, Python bindings and input validation.
#define NEARL_OBSERVABLE_TYPES(X)                                                                  \
  X(EXISTENCE, 1)                                                                                  \
  X(DIRECT_COUNT, 2)                                                                               \
  X(DISTINCT_COUNT, 3)                                                                             \
  X(MEAN_DISTANCE, 11)                                                                             \
  X(CUMULATIVE_WEIGHT, 12)                                                                         \
  X(DENSITY, 13)                                                                                   \
  X(DISPERSION, 14)                                                                                \
  X(ECCENTRICITY, 15)                                                                              \
  X(RADIUS_OF_GYRATION, 16)

#define NEARL_AGGREGATION_TYPES(X)                                                                 \
  X(MEAN, 1)                                                                                       \
  X(STANDARD_DEVIATION, 2)                                                                         \
  X(MEDIAN, 3)                                                                                     \
  X(VARIANCE, 4)                                                                                   \
  X(MAX, 5)                                                                                        \
  X(MIN, 6)                                                                                        \
  X(INFORMATION_ENTROPY, 7)                                                                        \
  X(DRIFT, 8)

#define NEARL_ENUM_ENTRY(name, value) name = value,
enum class ObservableType : int { NEARL_OBSERVABLE_TYPES(NEARL_ENUM_ENTRY) };
enum class AggregationType : int { NEARL_AGGREGATION_TYPES(NEARL_ENUM_ENTRY) };
#undef NEARL_ENUM_ENTRY

#endif
