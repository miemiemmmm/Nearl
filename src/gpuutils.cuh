// Created by: Yang Zhang
// Description: Utility functions for GPU acceleration

#ifndef GPU_UTILS_INCLUDED
#define GPU_UTILS_INCLUDED

#include "cuda_runtime.h"
#include "constants.h"

#include <sstream>
#include <stdexcept>
#include <vector>

// A failed CUDA call is otherwise silent: the kernels never run and the caller
// gets its zero-initialised buffer back as if it were a result. Wrap every
// runtime call in CUDA_CHECK and follow every kernel launch with
// CUDA_CHECK_KERNEL. Thrown as std::runtime_error, which pybind11 surfaces to
// Python as RuntimeError.
namespace nearl_cuda {
inline void check_failed(cudaError_t err, const char *expr, const char *file, int line) {
  // Report an allocation failure once. A later CUDA_CHECK_KERNEL must
  // not mistake the stale allocation error for a new launch failure.
  if (err == cudaErrorMemoryAllocation)
    (void)cudaGetLastError();
  std::ostringstream msg;
  msg << "CUDA error at " << file << ":" << line << " in `" << expr
      << "`: " << cudaGetErrorName(err) << " - " << cudaGetErrorString(err);
  throw std::runtime_error(msg.str());
}
} // namespace nearl_cuda

#define CUDA_CHECK(call)                                                                           \
  do {                                                                                             \
    cudaError_t nearl_err_ = (call);                                                               \
    if (nearl_err_ != cudaSuccess)                                                                 \
      nearl_cuda::check_failed(nearl_err_, #call, __FILE__, __LINE__);                             \
  } while (0)

// Only the launch itself is checked here; it is cheap and synchronous. Faults
// during execution surface at the cudaDeviceSynchronize() calls, which are
// wrapped in CUDA_CHECK too, so no extra synchronisation is introduced.
#define CUDA_CHECK_KERNEL() CUDA_CHECK(cudaGetLastError())


/**
 * @brief Long-lived GPU context that caches allocations and a CUDA stream.
 *
 * Rather than cudaMalloc/cudaFree around every kernel launch, host functions
 * can request buffers from this context. Buffers are grown on demand and kept
 * alive until finalize() (or process exit) so repeated calls of the same size
 * reuse the same device memory. This removes the dominant cudaMalloc overhead
 * seen in profiling.
 */
class DeviceContext {
public:
  static constexpr size_t NUM_SLOTS = 10;

  DeviceContext();
  ~DeviceContext() noexcept;

  // Non-copyable, non-movable
  DeviceContext(const DeviceContext &) = delete;
  DeviceContext &operator=(const DeviceContext &) = delete;

  // Create the CUDA stream and reserve initial buffers.
  void init();

  // Release all buffers and the stream.
  void finalize();

  bool valid() const { return initialized_; }
  int device() const { return device_; }

  cudaStream_t stream() const { return stream_; }

  /**
   * @brief Return a pointer to a buffer of at least @p min_bytes bytes.
   *
   * The pointer remains owned by the context. Callers must not free it. If the
   * slot's current capacity is smaller than @p min_bytes, the slot is reallocated.
   */
  void *get_buffer(size_t min_bytes, size_t slot);
  size_t buffer_capacity(size_t slot) const;

  float *get_buffer_f(size_t min_count, size_t slot) {
    return static_cast<float *>(get_buffer(min_count * sizeof(float), slot));
  }

  int *get_buffer_i(size_t min_count, size_t slot) {
    return static_cast<int *>(get_buffer(min_count * sizeof(int), slot));
  }

  // Convenience: block until all work on the context's stream is complete.
  void synchronize();

  // A pending result exclusively owns the reusable buffers until collection.
  // Host entry points defer their final wait only while such a result is pending.
  void begin_call();
  void end_call();
  void cancel_call() noexcept;
  bool pending() const { return pending_; }
  void *stage_input(const void *source, size_t bytes, size_t slot);
  void *get_host_buffer(size_t min_bytes, size_t slot);
  size_t host_buffer_capacity(size_t slot) const;

private:
  struct Buffer {
    void *ptr = nullptr;
    size_t capacity = 0;
  };

  void *resize_buffer(size_t slot, size_t bytes, bool pinned);
  bool pending_ = false;
  int device_ = -1;
  bool initialized_ = false;
  cudaStream_t stream_ = 0;
  Buffer buffers_[NUM_SLOTS];
  Buffer host_buffers_[NUM_SLOTS];
};

// Global context used by all host functions when initialized.  Falls back to
// per-call cudaMalloc/cudaFree when the context is not initialized.
DeviceContext *get_global_device_context();
void init_global_device_context();
void finalize_global_device_context();
bool global_device_context_valid();

// Named slots to avoid collisions when two buffers must coexist.
enum class BufferSlot {
  COORDS = 0,
  WEIGHTS = 1,
  DIMS = 2,
  OUTPUT_GRID = 3,
  TMP_GRID = 4,
  TRAJ_DYNAMICS = 5,
  PARTIAL_SUMS = 6,
  SCRATCH = 7,
  CELL_HEAD = 8,
  ATOM_NEXT = 9,
};


// Stage pageable input in the context's pinned storage before asynchronous upload.
void copy_h2d_async(DeviceContext *ctx, void *destination, const void *source, size_t bytes,
                    BufferSlot slot, cudaStream_t stream);
void sum_reduction_dispatch(float *array, int arr_length, float *partial_host);


// Frames are launched as blockIdx.y; beyond the grid limit the launch would
// fail with an opaque invalid-configuration error.
inline void check_frame_count(int frame_nr) {
  if (frame_nr > MAX_FRAME_NUMBER) {
    std::ostringstream msg;
    msg << "The number of frames " << frame_nr << " exceeds the maximum of " << MAX_FRAME_NUMBER
        << " that a single launch can cover.";
    throw std::runtime_error(msg.str());
  }
}


// The aggregation helpers below are templated on the *sequence*, not on the
// element type, so they accept either a plain array or a FrameSeries view of a
// strided column. Nothing needs to be staged into a per-thread buffer first.
struct FrameSeries {
  float *base;
  int stride;
  __device__ float &operator[](int i) const { return base[i * stride]; }
};


template <typename Seq> __device__ float max_device(Seq arr, const int N) {
  float value = arr[0];
  for (int i = 1; i < N; i++) {
    if (arr[i] > value) {
      value = arr[i];
    }
  }
  return value;
}


template <typename Seq> __device__ float min_device(Seq arr, const int N) {
  float value = arr[0];
  for (int i = 1; i < N; i++) {
    if (arr[i] < value) {
      value = arr[i];
    }
  }
  return value;
}


template <typename Seq> __device__ float sum_device(Seq arr, const int N) {
  float sum = 0.0f;
  for (int i = 0; i < N; i++) {
    sum += arr[i];
  }
  return sum;
}


template <typename Seq> __device__ float mean_device(Seq arr, const int N) {
  return sum_device(arr, N) / N;
}


// Welford: one pass, and no catastrophic cancellation for series whose spread
// is small next to their mean.
template <typename Seq> __device__ float variance_device(Seq arr, const int N) {
  float mean = 0.0f, m2 = 0.0f;
  for (int i = 0; i < N; i++) {
    const float delta = arr[i] - mean;
    mean += delta / (i + 1);
    m2 += delta * (arr[i] - mean);
  }
  return m2 / N;
}


template <typename Seq> __device__ float standard_deviation_device(Seq arr, const int N) {
  return sqrtf(variance_device(arr, N));
}


/**
 * @brief Calculates the information entropy of an array on the CUDA device.
 *
 * This function estimates the information entropy by first creating a probability
 * distribution of the elements in the input array. Each element is scaled and
 * rounded to produce a discrete set of values. The implementation assumes a finite
 * set of possible values (up to 256 unique values) after the scaling and rounding process.
 *
 * @tparam T Numerical data type of the array elements
 * @param Arr Pointer to the input array of type T located in device memory
 * @param N The number of elements in the input array
 * @return The computed information entropy as a float
 *
 * @note The function multiplies each array element by 10 and rounds it to
 *       the nearest integer to simplify the value range. This is a heuristic
 *       approach and might not be suitable for all types of data or applications.
 *
 */
template <typename T> __device__ float information_entropy_device(const T *Arr, const int N) {
  if (N <= 1) {
    return 0.0f;
  }
  int met_values[256] = {0};
  int met_counts[256] = {0};
  float entropy_val = 0.0f;

  for (int i = 0; i < N; i++) {
    // Trick to rounded any number to a int (1 digit)
    int val = Arr[i] * 10;
    bool met = false;
    for (int j = 0; j < 256; j++) {
      if (met_values[j] == val) {
        met = true;
        met_counts[j] += 1;
        break;
      }
    }
    if (!met) {
      for (int j = 0; j < 256; j++) {
        if (met_values[j] == 0) {
          met_values[j] = val;
          met_counts[j] = 1;
          break;
        }
      }
    }
  }
  // Calculate the result based on the probability distribution
  for (int i = 0; i < 256; i++) {
    if (met_values[i] == 0) {
      break;
    }
    float prob = static_cast<float>(met_counts[i]) / N;
    entropy_val -= prob * log2f(prob);
  }
  return entropy_val;
}


/**
 * @brief Calculates the information entropy of an array based on the histogram on the CUDA device.
 * In this function, it calculates the histogram with 16 bins based on the input array.
 * For each bin, calculate the probability and then the entropy.
 */
template <typename Seq>
__device__ float information_entropy_histogram_device(Seq arr, const int N) {
  if (N <= 1)
    return 0.0f;
  float min = arr[0];
  float max = arr[0];
  for (int i = 1; i < N; ++i) {
    if (arr[i] < min)
      min = arr[i];
    if (arr[i] > max)
      max = arr[i];
  }

  const float range = max - min;
  if (range == 0)
    return 0.0f;

  int hist[INFORMATION_ENTROPY_BINS] = {0};
  int bin = 0;
  float normalized = 0.0f;
  for (int i = 0; i < N; ++i) {
    normalized = static_cast<float>(arr[i] - min) / range;
    bin = static_cast<int>(normalized * INFORMATION_ENTROPY_BINS);
    if (bin >= INFORMATION_ENTROPY_BINS)
      bin = INFORMATION_ENTROPY_BINS - 1;
    hist[bin] += 1;
  }

  float entropy_val = 0.0f;
  float prob = 0.0f;
  for (int i = 0; i < INFORMATION_ENTROPY_BINS; ++i) {
    if (hist[i] > 0) {
      prob = static_cast<float>(hist[i]) / N;
      entropy_val -= prob * log2f(prob);
    }
  }
  return entropy_val;
}


/**
 * @brief Calculate the drift of a time-series data
 *
 * This function calculates the drift of a time-series data. The drift is defined as
 * the slope of the linear regression line fitted to the data points.
 *
 * @tparam T Numerical data type of the time-series data
 * @param arr Pointer to the input array of type T located in device memory
 * @param N The number of elements in the input array
 *
 * @return The computed drift value as a float
 *
 * @note The function assumes that the input array contains at least two elements.
 */
template <typename Seq> __device__ float slope_device(Seq arr, const int N) {
  if (N <= 1)
    return 0;

  float sum_x = 0, sum_y = 0, sum_xy = 0, sum_x2 = 0;
  for (int i = 0; i < N; i++) {
    sum_x += i;
    sum_y += arr[i];
    sum_xy += i * arr[i];
    // A frame index fits in 16 bits. Square it exactly before rounding to float,
    // including indices above 46340 where signed multiplication would overflow.
    static_assert(MAX_FRAME_NUMBER <= 65536);
    sum_x2 += static_cast<unsigned>(i) * static_cast<unsigned>(i);
  }

  const float denom = N * sum_x2 - sum_x * sum_x;
  if (denom == 0)
    return 0;
  return (N * sum_xy - sum_x * sum_y) / denom;
}


/**
 * @brief Calculates the median value of an array on the CUDA device
 *
 * This function firstly sorts the input array in ascending order via the bubble
 * sort algorithm. Then, it calculates the median value based on the number of
 * elements in the array
 *
 * @tparam T Numerical data type of the array elements
 * @param Arr Pointer to the input array of type T located in device memory
 * @param N The number of elements in the input array
 * @return The computed median value as a float
 *
 * @note Since this function modifies the input array in-place, make a copy of
 * the array before calling this function if the original order of elements
 * needs to be preserved.
 * @note This function uses bubble sort for sorting, which has O(N^2) complexity
 * and is not efficient for large arrays.
 *
 */
template <typename Seq> __device__ float median_device(Seq arr, const int N) {
  // Sorts @p arr in place. Callers pass a scratch buffer that is rebuilt on the
  // next call, so destroying the input is intentional.
  for (int i = 0; i < N; i++) {
    for (int j = i + 1; j < N; j++) {
      if (arr[i] > arr[j]) {
        const float temp = arr[i];
        arr[i] = arr[j];
        arr[j] = temp;
      }
    }
  }
  if (N % 2 == 0) {
    return (arr[N / 2 - 1] + arr[N / 2]) / 2;
  } else {
    return arr[N / 2];
  }
}


/**
 * @brief Calculates the cosine similarity between two vectors on the CUDA device.
 *
 * This function calculates the cosine similarity between two vectors of the same
 * dimension. The cosine similarity is a measure of similarity between two non-zero
 * vectors of an inner product space that measures the cosine of the angle between
 * them. The cosine of 0 degrees is 1, and it is less than 1 for any other angle.
 *
 * @tparam T Numerical data type of the vector elements
 * @param vec1 Pointer to the first vector of type T located in device memory
 * @param vec2 Pointer to the second vector of type T located in device memory
 * @param N The number of elements in the input vectors
 */
template <typename T> __device__ float cosine_similarity(const T *vec1, const T *vec2, int N) {
  float dot = 0;
  float norm1 = 0;
  float norm2 = 0;
  for (int i = 0; i < N; i++) {
    dot += vec1[i] * vec2[i];
    norm1 += vec1[i] * vec1[i];
    norm2 += vec2[i] * vec2[i];
  }
  return dot / (sqrtf(norm1) * sqrtf(norm2));
}


template <typename T>
__device__ void centroid_device(const T *coord, T *centroid, const int point_nr, const int dim) {
  for (int i = 0; i < dim; i++) {
    centroid[i] = 0;
  }
  for (int i = 0; i < point_nr; i++) {
    for (int j = 0; j < dim; j++) {
      centroid[j] += coord[i * dim + j];
    }
  }
  for (int i = 0; i < dim; i++) {
    centroid[i] /= point_nr;
  }
}


template <typename T>
__device__ void com_device(const T *coord, const T *mass, T *com, const int point_nr,
                           const int dim) {
  for (int i = 0; i < dim; i++) {
    com[i] = 0;
  }
  T total_mass = 0;
  for (int i = 0; i < point_nr; i++) {
    for (int j = 0; j < dim; j++) {
      com[j] += coord[i * dim + j] * mass[i];
    }
    total_mass += mass[i];
  }
  for (int i = 0; i < dim; i++) {
    com[i] /= total_mass;
  }
}


// To calculate the distance based gaussian map.
//
// The arithmetic is float regardless of T, so the computation stays in single
// precision. This is the innermost function of frame_interp_global.
template <typename T>
__device__ float gaussian_map_device(const T distance, const T mu, const T sigma) {
  if (sigma == 0) {
    return 0;
  } else {
    const float sigma_f = static_cast<float>(sigma);
    const float z = (static_cast<float>(distance) - static_cast<float>(mu)) / sigma_f;
    return expf(-0.5f * z * z) / (sigma_f * SQRT_2_PI);
  }
}

template <typename T>
__device__ double gaussian_map_nd_device(const T *x, const T *mu, const T *sigma, const int dim) {
  // this function aims to calculate the
  double ret = 1;
  for (int i = 0; i < dim; i++) {
    ret *= gaussian_map_device(x[i], mu[i], sigma[i]);
  }
  return ret;
}

template <typename T>
__device__ float distance_device(const T *coord1, const T *coord2, const int dim) {
  float sum = 0;
  for (int i = 0; i < dim; i++) {
    sum += (coord1[i] - coord2[i]) * (coord1[i] - coord2[i]);
  }
  return sqrtf(sum);
}

template <typename T> __device__ float square_distance_device(const T *coord1, const T *coord2) {
  float sum = 0;
  sum += (coord1[0] - coord2[0]) * (coord1[0] - coord2[0]);
  sum += (coord1[1] - coord2[1]) * (coord1[1] - coord2[1]);
  sum += (coord1[2] - coord2[2]) * (coord1[2] - coord2[2]);
  return sum;
}


// Global kernels
extern __global__ void sum_reduction_global(const float *d_in, float *d_out, const int N);
extern __global__ void normalize_array_global(float *d_in, const float sum, const float weight,
                                              const int N);
extern __global__ void voxel_addition_global(float *d_in, float *d_out, const int N);
extern __global__ void gridwise_aggregation_global(float *d_in, float *d_out, const int frame_nr,
                                                   const int gridpoint_nr, const int type_agg);


// Host functions
extern void aggregate_host(float *voxel_traj, float *tmp_grid, const int frame_number,
                           const int grid_number, const int type_agg);
extern float sum_reduction_host(float *array, const int arr_length);

// DeviceContext helpers (defined in gpuutils.cu)
extern DeviceContext *get_global_device_context();
extern void init_global_device_context();
extern void finalize_global_device_context();
extern bool global_device_context_valid();


#endif
