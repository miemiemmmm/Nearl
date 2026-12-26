// Created by: Yang Zhang
// Description: Python bindings for all actions in the library
// Functionality:
// 1. frame_voxelize: Voxelization of a single frame
// 2. frame_observation: Compute the observable for a single frame
// 3. marching_observer: Marching observer algorithm for a slice of frames/trajectory
// 4. density_flow: Property density flow for a slice of frames/trajectory
// 5. aggregate: Aggregate the observable from a slice of frames to a single frame
// 6. summation: Summation of the array on GPU
//
// GIL: every kernel launch below releases the GIL for the duration of the
// *_host call, so the CPU producer thread in nearl.featurizer can prepare the
// next task while a kernel is in flight. Each released block touches raw
// pointers only: the result array is allocated and zeroed before the release,
// and no Python object is read or written until after it.
//
// That makes this module re-entrant from Python, which the global DeviceContext
// is not -- it is one set of device buffers shared by every call. Exactly one
// thread may be inside these functions at a time. Featurizer.run honours that:
// a single consumer thread launches every kernel. A second consumer would need
// its own context.

#include <atomic>
#include <climits>
#include <exception>
#include <cmath>
#include <vector>
#include <iostream>
#include <memory>
#include <algorithm>
#include <utility>
#include <cstring>

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"

#include "constants.h"
#include "cpuutils.h" // For translate_coord
#include "gpuutils.cuh"
#include "voxelize.cuh"
#include "marching_observers.cuh"
#include "dlpack_interop.h"


namespace py = pybind11;


namespace {
using FloatInput = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IntInput = py::array_t<int, py::array::c_style | py::array::forcecast>;

// Validate before indexing a shape, allocating output or releasing the GIL.
// DynamicFeature passes flattened weights, while direct callers may use (F, N).
const int *check_grid(const py::buffer_info &coords, const py::buffer_info &weights,
                      const py::buffer_info &grid, bool trajectory, float spacing, float cutoff,
                      int channels = 0) {
  if (grid.ndim != 1 || grid.size != 3)
    throw py::value_error("grid_dims must have shape (3,)");
  const auto *dims = static_cast<const int *>(grid.ptr);
  int count = 1;
  for (int i = 0; i < 3; ++i) {
    if (dims[i] <= 0 || count > INT_MAX / dims[i])
      throw py::value_error("grid dimensions must be positive and fit the grid index range");
    count *= dims[i];
  }
  if (!std::isfinite(spacing) || spacing <= 0 || !std::isfinite(cutoff) || cutoff <= 0)
    throw py::value_error("spacing and cutoff must be finite and positive");
  if (coords.ndim != (trajectory ? 3 : 2) || coords.shape.back() != 3)
    throw py::value_error(trajectory ? "Expected coordinates (frames, atoms, 3)"
                                     : "Expected coordinates (atoms, 3)");
  const auto frames = trajectory ? coords.shape[0] : 1;
  const auto atoms = coords.shape[trajectory ? 1 : 0];
  if (frames < 1 || frames > MAX_FRAME_NUMBER)
    throw py::value_error("The number of frames " + std::to_string(frames) +
                          " is zero or exceeds the maximum of " + std::to_string(MAX_FRAME_NUMBER));
  if (count > INT_MAX / frames)
    throw py::value_error("Trajectory grid exceeds the supported index range");
  if (coords.size > INT_MAX)
    throw py::value_error("Coordinate array exceeds the supported index range");
  const bool flat = weights.ndim == 1 && weights.size == frames * atoms;
  const bool matrix =
      trajectory && weights.ndim == 2 && weights.shape[0] == frames && weights.shape[1] == atoms;
  if (channels) {
    if (weights.ndim != 2 || weights.shape[1] != frames * atoms)
      throw py::value_error("Expected one weight per channel, frame and atom");
  } else if (!flat && !matrix)
    throw py::value_error("Expected one weight per atom per frame");
  return dims;
}

// A Gaussian normalization box includes the padded lattice even on a 1x1x1
// output. An integral center can span 2 * radius + 1 points on every axis.
void check_normalization_box(const int *dims, float spacing, float cutoff,
                             py::ssize_t coordinate_count) {
  if (coordinate_count == 0)
    return;
  constexpr long long max_width = 1290;
  static_assert(max_width * max_width * max_width <= INT_MAX &&
                (max_width + 1) * (max_width + 1) * (max_width + 1) > INT_MAX);
  if (static_cast<double>(cutoff) >= (max_width / 2) * static_cast<double>(spacing) ||
      !std::isfinite(cutoff + spacing) || !std::isnormal(spacing))
    throw py::value_error("Gaussian normalization box exceeds the supported index range (cutoff / "
                          "spacing must be below 645 and padding must be representable)");
  // Include one extra lattice step for rounding in the device padding calculation.
  const int padding = static_cast<int>(static_cast<double>(cutoff) / spacing) + 2;
  for (int i = 0; i < 3; ++i)
    if (dims[i] > INT_MAX - 2 * padding)
      throw py::value_error("Padded grid exceeds the supported index range");
}

void check_sigma(float sigma) {
  if (!std::isfinite(sigma) || sigma <= 0)
    throw py::value_error("sigma must be finite and positive");
}

py::array_t<float> reference_voxelize(FloatInput coords, FloatInput weights, IntInput grid,
                                      float spacing, float cutoff, float sigma) {
  check_sigma(sigma);
  const int *dims =
      check_grid(coords.request(), weights.request(), grid.request(), false, spacing, cutoff);
  py::array_t<float> ret({dims[0], dims[1], dims[2]});
  std::fill_n(ret.mutable_data(), ret.size(), 0.0f);
  voxelize_host_cpu(ret.mutable_data(), coords.data(), weights.data(), dims, spacing,
                    coords.shape(0), cutoff, sigma);
  return ret;
}

// A deferred command can be collected or dropped on another Python thread.
// Never block while holding the GIL: the owner may need it to finish a call.
// This is separate from DeviceContext::pending(), which also controls whether
// a kernel must synchronize before returning.
std::atomic_flag context_busy = ATOMIC_FLAG_INIT;

class ExclusiveAccess {
public:
  explicit ExclusiveAccess(std::atomic_flag &flag = context_busy,
                           const char *message = "Collect the previous CUDA result before dispatch")
      : flag_(&flag) {
    if (flag_->test_and_set(std::memory_order_acquire))
      throw std::runtime_error(message);
  }
  ExclusiveAccess(const ExclusiveAccess &) = delete;
  ExclusiveAccess &operator=(const ExclusiveAccess &) = delete;
  ExclusiveAccess(ExclusiveAccess &&other) noexcept : flag_(std::exchange(other.flag_, nullptr)) {}
  ~ExclusiveAccess() { release(); }

  void release() noexcept {
    if (flag_) {
      flag_->clear(std::memory_order_release);
      flag_ = nullptr;
    }
  }

private:
  std::atomic_flag *flag_;
};

// The context owns one reusable pinned output buffer; collection copies it into NumPy memory.
class CommandExecution {
public:
  CommandExecution(size_t count, bool reduce = false) : reduce_(reduce) {
    init_global_device_context();
    ctx_ = get_global_device_context();
    if (ctx_->pending())
      throw std::runtime_error("Collect the previous CUDA result before dispatch");
    output_data_ = static_cast<float *>(ctx_->get_host_buffer(
        std::max(count, size_t(1)) * sizeof(float), static_cast<size_t>(BufferSlot::SCRATCH)));
    output_count_ = count;
    ctx_->begin_call();
    active_ = true;
  }

  CommandExecution(const CommandExecution &) = delete;
  CommandExecution &operator=(const CommandExecution &) = delete;
  CommandExecution &operator=(CommandExecution &&) = delete;

  // Transfer the pending call so the moved-from destructor cannot drain it.
  CommandExecution(CommandExecution &&other) noexcept
      : access_(std::move(other.access_)), ctx_(std::exchange(other.ctx_, nullptr)),
        active_(std::exchange(other.active_, false)), reduce_(other.reduce_),
        output_data_(std::exchange(other.output_data_, nullptr)),
        output_count_(other.output_count_), value_(std::move(other.value_)) {}

  ~CommandExecution() {
    if (active_)
      ctx_->cancel_call();
  }
  float *data() { return output_data_; }
  py::object result() {
    ExclusiveAccess collection(collecting_, "CUDA result is already being collected");
    if (active_) {
      {
        // Release the GIL across the wait, not just across the launch. Since the
        // dispatch became asynchronous the *_host calls return immediately, so
        // the release inside them spans almost nothing while the real kernel
        // time is spent here in end_call() -> synchronize(). Holding the GIL
        // through it freezes the featurizer's CPU producer for every kernel and
        // costs exactly the overlap the pipeline exists to win.
        py::gil_scoped_release release;
        ctx_->end_call();
      }
      active_ = false;
    }
    if (!value_) {
      if (reduce_) {
        float sum = 0;
        for (size_t i = 0; i < output_count_; ++i)
          sum += output_data_[i];
        value_ = py::float_(sum);
      } else {
        py::array_t<float> output(static_cast<py::ssize_t>(output_count_));
        // Copy out before reusing the context's pinned buffer; NumPy must own
        // independent storage because the next command overwrites that buffer.
        if (output_count_)
          std::memcpy(output.mutable_data(), output_data_, output_count_ * sizeof(float));
        value_ = std::move(output);
      }
    }
    // Keep ownership through the NumPy copy, even after end_call clears pending.
    access_.release();
    return value_;
  }

private:
  ExclusiveAccess access_;
  std::atomic_flag collecting_ = ATOMIC_FLAG_INIT;
  DeviceContext *ctx_ = nullptr;
  bool active_ = false;
  bool reduce_;
  float *output_data_ = nullptr;
  size_t output_count_ = 0;
  py::object value_;
};

void check_observable(int id) {
  switch (static_cast<ObservableType>(id)) {
#define ACCEPT_ID(name, value)                                                                     \
  case ObservableType::name:                                                                       \
    return;
    NEARL_OBSERVABLE_TYPES(ACCEPT_ID)
#undef ACCEPT_ID
  }
  throw py::value_error("The observable type is not supported");
}

void check_aggregation(int id) {
  switch (static_cast<AggregationType>(id)) {
#define ACCEPT_ID(name, value)                                                                     \
  case AggregationType::name:                                                                      \
    return;
    NEARL_AGGREGATION_TYPES(ACCEPT_ID)
#undef ACCEPT_ID
  }
  throw py::value_error("The aggregation type is not supported");
}

// Keep the public synchronous API and expose internal deferred variants for the featurizer.
template <class... Args, class... Extra>
void bind_action(py::module_ &m, const char *name, CommandExecution (*dispatch)(Args...),
                 const Extra &...extra) {
  m.def(name, [dispatch](Args... args) { return dispatch(args...).result(); }, extra...);
  m.def((std::string("_dispatch_") + name).c_str(), dispatch, extra...);
}


/**
 * @brief
 * Perform the voxelization of a trajectory
 *
 * @param arr_traj: The input array of coordinates
 * @param arr_weights: The input array of weights
 * @param grid_dims: The dimensions of the grid
 * @param spacing: The spacing between the grid points
 * @param cutoff: The cutoff distance for the voxelization
 * @param sigma: The sigma value for the Gaussian kernel
 * @param type_agg: The type of aggregation to use
 * @return py::array_t<float>: The output array of the observable
 *
 * @note
 * The input array of coordinates should be one single frame shaped (atom_nr, 3)
 * The input array of weights should be one single frame shaped (atom_nr)
 * The input array of dimensions should be shaped (3)
 * The output array is shaped (grid_dims[0] * grid_dims[1] * grid_dims[2]). Need to reshape it in
 * the python code.
 */
CommandExecution do_voxelize(FloatInput arr_coords, FloatInput arr_weights, IntInput grid_dims,
                             const float spacing, const float cutoff, const float sigma,
                             const int auto_translate) {
  py::buffer_info buf_coords = arr_coords.request();
  py::buffer_info buf_weights = arr_weights.request();
  py::buffer_info buf_dims = grid_dims.request();

  check_sigma(sigma);
  const int *dims = check_grid(buf_coords, buf_weights, buf_dims, false, spacing, cutoff);
  check_normalization_box(dims, spacing, cutoff, buf_coords.size);
  const int atom_nr = buf_coords.shape[0];
  const int gridpoint_nr = dims[0] * dims[1] * dims[2];

  const float *coords = static_cast<const float *>(buf_coords.ptr);
  std::vector<float> translated;
  if (auto_translate && atom_nr) {
    translated.assign(coords, coords + buf_coords.size);
    translate_coord(translated.data(), atom_nr, dims, spacing);
    coords = translated.data();
  }

  // Initialize the return array and launch the computation kernel
  CommandExecution result(gridpoint_nr);
  {
    py::gil_scoped_release release;
    voxelize_host(result.data(), coords, static_cast<float *>(buf_weights.ptr), dims, spacing,
                  atom_nr, cutoff, sigma);
  }
  return result;
}


/**
 * @brief
 * Perform the marching observers algorithm to convert a slice of coordinate sets to a 3D grid
 *
 * @param arr_coord: The input array of coordinates, shaped (frame_nr, atom_nr, 3)
 * @param arr_weights: The input array of weights
 * @param arr_dims: The dimensions of the grid
 * @param spacing: The spacing between the grid points
 * @param cutoff: The cutoff distance for the marching observers algorithm
 * @param type_obs: The type of observable to compute
 * @param type_agg: The type of aggregation to use
 * @return py::array_t<float>: The output array of the observable
 *
 * @note
 * The input array of coordinates must have the shape (frame_nr, atom_nr, 3)
 * The input array of weights must have the shape (frame_nr, atom_nr)
 * The input array of dimensions must have the shape (3)
 * The output array is shaped (arr_dims[0] * arr_dims[1] * arr_dims[2]). Need to reshape it to in
 * the python code.
 *
 */
CommandExecution do_marching_observers(FloatInput arr_coord, FloatInput arr_weights,
                                       IntInput arr_dims, const float spacing, const float cutoff,
                                       const int type_obs, const int type_agg) {
  check_observable(type_obs);
  check_aggregation(type_agg);
  py::buffer_info buf_coord = arr_coord.request();
  py::buffer_info buf_weights = arr_weights.request();
  py::buffer_info buf_dims = arr_dims.request();

  const int *dims = check_grid(buf_coord, buf_weights, buf_dims, true, spacing, cutoff);
  const int frame_nr = buf_coord.shape[0];
  const int atom_nr = buf_coord.shape[1];
  const int gridpoint_nr = dims[0] * dims[1] * dims[2];

  CommandExecution result(gridpoint_nr);
  {
    py::gil_scoped_release release;
    marching_observer_host(result.data(), static_cast<float *>(buf_coord.ptr),
                           static_cast<float *>(buf_weights.ptr), dims, spacing, frame_nr, atom_nr,
                           cutoff, type_obs, type_agg);
  }

  return result;
}


/**
 * @brief
 * Perform property density flow for a slice of frames in a trajectory
 *
 * @param arr_traj: The input array of coordinates
 * @param arr_weights: The input array of weights
 * @param grid_dims: The dimensions of the grid
 * @param spacing: The spacing between the grid points
 * @param cutoff: The cutoff distance for the voxelization
 * @param sigma: The sigma value for the Gaussian kernel
 * @param type_agg: The type of aggregation to use
 * @return py::array_t<float>: The output array of the observable
 *
 * @note
 * The input array of coordinates must have the shape (frame_nr, atom_nr, 3)
 * The input array of weights must have the shape (frame_nr, atom_nr)
 * The input array of dimensions must have the shape (3)
 * The output array is shaped (arr_dims[0] * arr_dims[1] * arr_dims[2]). Need to reshape it to in
 * the python code.
 */
CommandExecution do_traj_voxelize(FloatInput arr_traj, FloatInput arr_weights, IntInput grid_dims,
                                  const float spacing, const float cutoff, const float sigma,
                                  const int type_agg) {
  check_aggregation(type_agg);
  py::buffer_info buf_traj = arr_traj.request();
  py::buffer_info buf_weights = arr_weights.request();
  py::buffer_info buf_dims = grid_dims.request();

  check_sigma(sigma);
  const int *dims = check_grid(buf_traj, buf_weights, buf_dims, true, spacing, cutoff);
  check_normalization_box(dims, spacing, cutoff, buf_traj.size);
  const int frame_nr = buf_traj.shape[0];
  const int atom_nr = buf_traj.shape[1];
  const int gridpoint_nr = dims[0] * dims[1] * dims[2];

  // Initialize the return array, and launch the computation kernel
  CommandExecution result(gridpoint_nr);
  {
    py::gil_scoped_release release;
    trajectory_voxelization_host(result.data(), static_cast<float *>(buf_traj.ptr),
                                 static_cast<float *>(buf_weights.ptr), dims, spacing, frame_nr,
                                 atom_nr, cutoff, sigma, type_agg);
  }
  return result;
}


// A single pending call owns every staging slot until all channels finish.
py::array_t<float> density_channels(FloatInput xyz, FloatInput weights, IntInput grid,
                                    float spacing, float cutoff, float sigma, int agg) {
  check_sigma(sigma);
  check_aggregation(agg);
  if (weights.ndim() != 2 || weights.shape(0) < 1 || weights.shape(0) > 8)
    throw py::value_error("Expected one to eight flattened weight rows");
  const int channels = weights.shape(0);
  const int *dims =
      check_grid(xyz.request(), weights.request(), grid.request(), true, spacing, cutoff, channels);
  check_normalization_box(dims, spacing, cutoff, xyz.size());
  const int points = dims[0] * dims[1] * dims[2];
  const int frames = xyz.shape(0), atoms = xyz.shape(1);
  const float *coords = xyz.data(), *columns = weights.data();
  CommandExecution call(static_cast<size_t>(channels) * points);
  {
    py::gil_scoped_release release;
    trajectory_voxelization_host(call.data(), coords, columns, dims, spacing, frames, atoms, cutoff,
                                 sigma, agg, channels);
  }
  auto out = call.result().cast<py::array_t<float>>();
  out.resize({channels, points});
  return out;
}

CommandExecution do_aggregation(py::object source, const int type_agg) {
  check_aggregation(type_agg);
  // Check before narrowing dimensions or materializing a strided or non-float input.
  auto arr = py::array::ensure(source);
  if (!arr)
    throw py::type_error("Expected an array-like aggregation input");
  if (arr.ndim() != 2 || arr.shape(1) < 1)
    throw py::value_error("Expected (frames, grid points) with at least one grid point");
  if (arr.shape(0) > MAX_FRAME_NUMBER)
    throw std::runtime_error("The number of frames " + std::to_string(arr.shape(0)) +
                             " exceeds the maximum of " + std::to_string(MAX_FRAME_NUMBER));
  // With zero frames the kernel still writes one zero per grid point.
  if (arr.shape(1) > INT_MAX / std::max<py::ssize_t>(1, arr.shape(0)))
    throw py::value_error("Aggregation input exceeds the supported index range");
  const int frame_nr = arr.shape(0);
  const int gridpoint_nr = arr.shape(1);
  // Match the original pybind11 FloatInput caster for failed conversions.
  auto input = FloatInput::ensure(arr);
  if (!input)
    throw py::type_error("Expected aggregation input convertible to float32");
  py::buffer_info buf_arr = input.request();
  CommandExecution result(gridpoint_nr);

  {
    py::gil_scoped_release release;
    aggregate_host(static_cast<float *>(buf_arr.ptr), result.data(), frame_nr, gridpoint_nr,
                   type_agg);
  }

  return result;
}

CommandExecution do_summation(FloatInput arr) {
  py::buffer_info buf_arr = arr.request();
  const int arr_length = buf_arr.shape[0];
  CommandExecution result((arr_length + BLOCK_SIZE - 1) / BLOCK_SIZE, true);
  {
    py::gil_scoped_release release;
    if (arr_length)
      sum_reduction_dispatch(static_cast<float *>(buf_arr.ptr), arr_length, result.data());
  }
  return result;
}

CommandExecution do_frame_observation(FloatInput coord_arr, FloatInput weight_arr,
                                      IntInput dims_arr, const float spacing, const float cutoff,
                                      const int type_obs) {
  check_observable(type_obs);
  py::buffer_info buf_coords = coord_arr.request();
  py::buffer_info buf_weights = weight_arr.request();
  py::buffer_info buf_dims = dims_arr.request();

  const int *dims = check_grid(buf_coords, buf_weights, buf_dims, false, spacing, cutoff);
  const int atom_nr = buf_coords.shape[0];
  const int gridpoint_nr = dims[0] * dims[1] * dims[2];

  CommandExecution result(gridpoint_nr);

  {
    py::gil_scoped_release release;
    observe_frame_host(result.data(), static_cast<float *>(buf_coords.ptr),
                       static_cast<float *>(buf_weights.ptr), dims, spacing, atom_nr, cutoff,
                       type_obs);
  }

  return result;
}

} // namespace


void do_init_context() {
  if (global_device_context_valid())
    return;
  ExclusiveAccess access;
  init_global_device_context();
}

void do_finalize_context() {
  ExclusiveAccess access(context_busy,
                         "Collect the pending CUDA result before finalizing the context");
  finalize_global_device_context();
}

bool do_context_valid() { return global_device_context_valid(); }

size_t do_buffer_capacity(const std::string &name) {
  ExclusiveAccess access;
  auto *ctx = get_global_device_context();
  if (!ctx || !ctx->valid())
    return 0;
  if (name == "coords")
    return ctx->buffer_capacity(static_cast<size_t>(BufferSlot::COORDS));
  if (name == "weights")
    return ctx->buffer_capacity(static_cast<size_t>(BufferSlot::WEIGHTS));
  if (name == "output")
    return ctx->buffer_capacity(static_cast<size_t>(BufferSlot::OUTPUT_GRID));
  if (name == "trajectory")
    return ctx->buffer_capacity(static_cast<size_t>(BufferSlot::TRAJ_DYNAMICS));
  if (name == "cells")
    return ctx->buffer_capacity(static_cast<size_t>(BufferSlot::CELL_HEAD));
  if (name == "atom_next")
    return ctx->buffer_capacity(static_cast<size_t>(BufferSlot::ATOM_NEXT));
  throw py::value_error("Unknown device buffer: " + name);
}

size_t do_host_buffer_capacity(const std::string &name) {
  ExclusiveAccess access;
  auto *ctx = get_global_device_context();
  if (!ctx || !ctx->valid())
    return 0;
  if (name == "coords")
    return ctx->host_buffer_capacity(static_cast<size_t>(BufferSlot::COORDS));
  if (name == "weights")
    return ctx->host_buffer_capacity(static_cast<size_t>(BufferSlot::WEIGHTS));
  if (name == "dims")
    return ctx->host_buffer_capacity(static_cast<size_t>(BufferSlot::DIMS));
  if (name == "output")
    return ctx->host_buffer_capacity(static_cast<size_t>(BufferSlot::SCRATCH));
  throw py::value_error("Unknown pinned host buffer: " + name);
}


// Where a grid is written: either the caller's own DLPack buffer, or a fresh
// DeviceArray handed back through DLPack. One class so each command has a
// single body instead of one per destination.
class GridDestination {
public:
  GridDestination(const py::object &out, const int *dims) {
    const int device = nearl_dlpack::current_device();
    auto *active = get_global_device_context();
    if (active && active->valid() && active->device() != device)
      throw py::value_error("DeviceContext belongs to a different CUDA device");
    if (out.is_none()) {
      allocated_ = std::unique_ptr<nearl_dlpack::DeviceArray>(
          new nearl_dlpack::DeviceArray(std::vector<int64_t>{dims[0], dims[1], dims[2]}, device));
      data_ = allocated_->data();
      return;
    }
    DeviceContext *ctx = get_global_device_context();
    cudaStream_t stream = (ctx && ctx->valid()) ? ctx->stream() : nullptr;
    imported_ = nearl_dlpack::import_output(out, stream, dims, device);
    data_ = imported_.data();
  }

  ~GridDestination() noexcept {
    // Successful device commands synchronize themselves. On a failed launch
    // or copy, drain any earlier work before the output and lease are released.
    if (std::uncaught_exceptions() > 0) {
      auto *ctx = get_global_device_context();
      py::gil_scoped_release release;
      (void)cudaStreamSynchronize(ctx && ctx->valid() ? ctx->stream() : nullptr);
    }
  }

  float *data() const { return data_; }

  // None when the caller supplied the buffer: nearl.commands returns the
  // caller's own object in that case, as numpy's out= does.
  py::object result() {
    if (allocated_)
      return py::cast(allocated_.release(), py::return_value_policy::take_ownership);
    return py::none();
  }

private:
  // Acquire before invoking any exporter callbacks, release after DLPack cleanup.
  ExclusiveAccess access_;
  std::unique_ptr<nearl_dlpack::DeviceArray> allocated_;
  nearl_dlpack::ImportedTensor imported_;
  float *data_ = nullptr;
};


void density_channels_into(FloatInput xyz, FloatInput weights, IntInput grid, float spacing,
                           float cutoff, float sigma, int agg, py::object out, int rows, int row) {
  check_sigma(sigma);
  check_aggregation(agg);
  if (weights.ndim() != 2 || weights.shape(0) < 1 || weights.shape(0) > 8)
    throw py::value_error("Expected one to eight flattened weight rows");
  const int channels = weights.shape(0);
  const int *dims =
      check_grid(xyz.request(), weights.request(), grid.request(), true, spacing, cutoff, channels);
  check_normalization_box(dims, spacing, cutoff, xyz.size());
  const int points = dims[0] * dims[1] * dims[2];
  if (out.is_none() || row < 0 || row >= rows || rows > INT_MAX / channels / points)
    throw py::value_error("Invalid CUDA output batch or row");
  const int shape[] = {channels, rows, points};
  GridDestination destination(out, shape);
  const int frames = xyz.shape(0), atoms = xyz.shape(1);
  const float *coords = xyz.data(), *columns = weights.data();
  py::gil_scoped_release release;
  trajectory_voxelization_host(destination.data() + row * points, coords, columns, dims, spacing,
                               frames, atoms, cutoff, sigma, agg, channels, rows);
}

py::object do_voxelize_dlpack(FloatInput arr_coords, FloatInput arr_weights, IntInput grid_dims,
                              const float spacing, const float cutoff, const float sigma,
                              py::object out) {
  py::buffer_info buf_coords = arr_coords.request();
  py::buffer_info buf_weights = arr_weights.request();
  py::buffer_info buf_dims = grid_dims.request();

  check_sigma(sigma);
  const int *dims = check_grid(buf_coords, buf_weights, buf_dims, false, spacing, cutoff);
  check_normalization_box(dims, spacing, cutoff, buf_coords.size);
  const int atom_nr = buf_coords.shape[0];

  // Destroyed after the GIL is reacquired below: releasing an imported tensor
  // decrefs the producer's Python object.
  GridDestination dest(out, dims);
  {
    py::gil_scoped_release release;
    voxelize_host_into(dest.data(), static_cast<float *>(buf_coords.ptr),
                       static_cast<float *>(buf_weights.ptr), dims, spacing, atom_nr, cutoff,
                       sigma);
  }
  return dest.result();
}


py::object do_traj_voxelize_dlpack(FloatInput arr_traj, FloatInput arr_weights, IntInput grid_dims,
                                   const float spacing, const float cutoff, const float sigma,
                                   const int type_agg, py::object out) {
  check_aggregation(type_agg);
  py::buffer_info buf_traj = arr_traj.request();
  py::buffer_info buf_weights = arr_weights.request();
  py::buffer_info buf_dims = grid_dims.request();

  check_sigma(sigma);
  const int *dims = check_grid(buf_traj, buf_weights, buf_dims, true, spacing, cutoff);
  check_normalization_box(dims, spacing, cutoff, buf_traj.size);
  const int frame_nr = buf_traj.shape[0];
  const int atom_nr = buf_traj.shape[1];

  GridDestination dest(out, dims);
  {
    py::gil_scoped_release release;
    trajectory_voxelization_host_into(dest.data(), static_cast<float *>(buf_traj.ptr),
                                      static_cast<float *>(buf_weights.ptr), dims, spacing,
                                      frame_nr, atom_nr, cutoff, sigma, type_agg);
  }
  return dest.result();
}


py::object do_marching_observers_dlpack(FloatInput arr_coord, FloatInput arr_weights,
                                        IntInput arr_dims, const float spacing, const float cutoff,
                                        const int type_obs, const int type_agg, py::object out) {
  check_observable(type_obs);
  check_aggregation(type_agg);
  py::buffer_info buf_coord = arr_coord.request();
  py::buffer_info buf_weights = arr_weights.request();
  py::buffer_info buf_dims = arr_dims.request();

  const int *dims = check_grid(buf_coord, buf_weights, buf_dims, true, spacing, cutoff);
  const int frame_nr = buf_coord.shape[0];
  const int atom_nr = buf_coord.shape[1];

  GridDestination dest(out, dims);
  {
    py::gil_scoped_release release;
    marching_observer_host_into(dest.data(), static_cast<float *>(buf_coord.ptr),
                                static_cast<float *>(buf_weights.ptr), dims, spacing, frame_nr,
                                atom_nr, cutoff, type_obs, type_agg);
  }
  return dest.result();
}


py::object do_frame_observation_dlpack(FloatInput coord_arr, FloatInput weight_arr,
                                       IntInput dims_arr, const float spacing, const float cutoff,
                                       const int type_obs, py::object out) {
  check_observable(type_obs);
  py::buffer_info buf_coords = coord_arr.request();
  py::buffer_info buf_weights = weight_arr.request();
  py::buffer_info buf_dims = dims_arr.request();

  const int *dims = check_grid(buf_coords, buf_weights, buf_dims, false, spacing, cutoff);
  const int atom_nr = buf_coords.shape[0];

  GridDestination dest(out, dims);
  {
    py::gil_scoped_release release;
    observe_frame_host_into(dest.data(), static_cast<float *>(buf_coords.ptr),
                            static_cast<float *>(buf_weights.ptr), dims, spacing, atom_nr, cutoff,
                            type_obs);
  }
  return dest.result();
}


PYBIND11_MODULE(all_actions, m) {
  auto observable = py::enum_<ObservableType>(m, "ObservableType");
#define BIND_ID(name, id) observable.value(#name, ObservableType::name);
  NEARL_OBSERVABLE_TYPES(BIND_ID)
#undef BIND_ID
  auto aggregation = py::enum_<AggregationType>(m, "AggregationType");
#define BIND_ID(name, id) aggregation.value(#name, AggregationType::name);
  NEARL_AGGREGATION_TYPES(BIND_ID)
#undef BIND_ID

  py::class_<CommandExecution>(m, "_CommandExecution").def("result", &CommandExecution::result);
  m.def("_reference_voxelize", &reference_voxelize);
  bind_action(m, "frame_voxelize", &do_voxelize, py::arg("coords"), py::arg("weights"),
              py::arg("grid_dims"), py::arg("spacing"), py::arg("cutoff"), py::arg("sigma"),
              py::arg("auto_translate"), "Voxelize a set of coordinates and weights");

  bind_action(m, "frame_observation", &do_frame_observation, py::arg("coords"), py::arg("weights"),
              py::arg("dims"), py::arg("spacing"), py::arg("cutoff"), py::arg("type_obs"),
              "Compute the observable for a single frame");

  bind_action(m, "marching_observer", &do_marching_observers, py::arg("coords"), py::arg("weights"),
              py::arg("dims"), py::arg("spacing"), py::arg("cutoff"), py::arg("type_obs"),
              py::arg("type_agg"), "Marching cubes algorithm to create a mesh from a 3D grid");

  m.def("_density_channels_into", &density_channels_into);
  m.def("_density_channels", &density_channels);
  bind_action(m, "density_flow", &do_traj_voxelize, py::arg("traj"), py::arg("weights"),
              py::arg("grid_dims"), py::arg("spacing"), py::arg("cutoff"), py::arg("sigma"),
              py::arg("type_agg"), "Voxelize a trajectory");
  // Save the binding before Python callers can replace it.
  m.attr("_native_density_flow") = m.attr("density_flow");
  m.attr("_native_frame_voxelize") = m.attr("frame_voxelize");
  m.attr("_native_marching_observer") = m.attr("marching_observer");

  bind_action(m, "aggregate", &do_aggregation, py::arg("arr"), py::arg("type_agg"),
              "Aggregate the observable (nframes, ngridpoints) to a single frame (ngridpoints)");

  bind_action(m, "summation", &do_summation, py::arg("arr"), "Summation of the array on GPU");

  m.def("init_context", &do_init_context,
        "Create the persistent DeviceContext (CUDA stream + cached buffers).");
  m.def("finalize_context", &do_finalize_context,
        "Destroy the persistent DeviceContext and release cached GPU memory.");
  m.def("context_valid", &do_context_valid,
        "Return True if the persistent DeviceContext is active.");
  m.def("_buffer_capacity", &do_buffer_capacity, py::arg("name"),
        "Return the current capacity of a named reusable device buffer.");
  m.def("_host_buffer_capacity", &do_host_buffer_capacity, py::arg("name"),
        "Return the current capacity of a named reusable pinned host buffer.");

  nearl_dlpack::register_device_array(m);

  // out=None allocates a DeviceArray and returns it; passing a DLPack-capable
  // object writes into that object's memory and returns None.
  m.def("frame_voxelize_dlpack", &do_voxelize_dlpack, py::arg("coords"), py::arg("weights"),
        py::arg("grid_dims"), py::arg("spacing"), py::arg("cutoff"), py::arg("sigma"),
        py::kw_only(), py::arg("out") = py::none(),
        "Voxelize a set of coordinates and weights into CUDA memory.");

  m.def("frame_observation_dlpack", &do_frame_observation_dlpack, py::arg("coords"),
        py::arg("weights"), py::arg("dims"), py::arg("spacing"), py::arg("cutoff"),
        py::arg("type_obs"), py::kw_only(), py::arg("out") = py::none(),
        "Compute the observable for a single frame into CUDA memory.");

  m.def("marching_observer_dlpack", &do_marching_observers_dlpack, py::arg("coords"),
        py::arg("weights"), py::arg("dims"), py::arg("spacing"), py::arg("cutoff"),
        py::arg("type_obs"), py::arg("type_agg"), py::kw_only(), py::arg("out") = py::none(),
        "Marching observers on a frame slice into CUDA memory.");

  m.def("density_flow_dlpack", &do_traj_voxelize_dlpack, py::arg("traj"), py::arg("weights"),
        py::arg("grid_dims"), py::arg("spacing"), py::arg("cutoff"), py::arg("sigma"),
        py::arg("type_agg"), py::kw_only(), py::arg("out") = py::none(),
        "Voxelize a trajectory into CUDA memory.");
  m.attr("_native_density_flow_dlpack") = m.attr("density_flow_dlpack");
}
