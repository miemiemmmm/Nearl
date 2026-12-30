// Created by: Yang Zhang
// Description: The CUDA implementation of the property density flow algorithm

#include <algorithm>
#include <iostream>
#include <memory>

#include "constants.h"
#include "cpuutils.h"   // For gaussian_map
#include "gpuutils.cuh" // For CUDA kernels and DeviceContext
#include "voxelize.cuh"

/**
 * @brief Per-atom Gaussian density on the full grid (legacy one-atom kernel).
 *
 * Each thread evaluates the Gaussian contribution of a single atom (coord) to
 * one grid point. The result is written to interpolated[task_index]. This kernel
 * is currently only used by the old _voxelize_host_old path.
 */
__global__ void coordi_interp_global(const float *coord, float *interpolated, int3 dims,
                                     const float spacing, const float cutoff, const float sigma) {
  unsigned int task_index = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int grid_size = dims.x * dims.y * dims.z;
  if (task_index >= grid_size)
    return;

  // Compute the grid coordinate from the grid index
  float grid_coord[3] = {static_cast<float>(task_index / (dims.y * dims.z)) * spacing,
                         static_cast<float>((task_index / dims.z) % dims.y) * spacing,
                         static_cast<float>(task_index % dims.z) * spacing};
  float dist_square = 0.0f;
  for (int i = 0; i < 3; ++i) {
    dist_square += (coord[i] - grid_coord[i]) * (coord[i] - grid_coord[i]);
  }
  // Process the interpolated array with the task_index (Should not be race conditions)
  if (dist_square < cutoff * cutoff) {
    interpolated[task_index] = gaussian_map_device(sqrt(dist_square), 0.0f, sigma);
  } else {
    // Set to 0 to avoid reuse of the previous value
    interpolated[task_index] = 0.0f;
  }
}


// A thread visits many lattice points in a large cutoff box. Precompute
// both scaled reciprocals once and recover the remainders without a third division.
template <bool Large> struct BoxIndex {
  unsigned ny, nz, inv_plane = 0, inv_row = 0;

  __device__ BoxIndex(unsigned y, unsigned z, unsigned count) : ny(y), nz(z) {
    // Only positive, non-empty boxes are visited. With divisor d and index i,
    // ceil(2^32 / d) overestimates the scaled quotient by less than i / 2^32.
    // When i*d < 2^32 this is less than 1/d, so truncation is exact.
    if constexpr (Large) {
      if (count > 0 && z > 1 && static_cast<unsigned long long>(count) * y * z <= (1ull << 32)) {
        inv_plane = 0xffffffffu / (y * z) + 1;
        inv_row = 0xffffffffu / z + 1;
      }
    }
  }

  __device__ int3 offset(unsigned index) const {
    const unsigned plane = inv_plane ? __umulhi(index, inv_plane) : index / (ny * nz);
    const unsigned row = inv_row ? __umulhi(index, inv_row) : index / nz;
    return make_int3(plane, row - plane * ny, index - row * nz);
  }
};

/**
 * @brief Per-frame Gaussian density voxelization using one CUDA block per atom.
 *
 * Each block owns one atom of one frame (blockIdx.x selects the atom,
 * blockIdx.y the frame). Threads first sum the unweighted Gaussian density
 * over a cutoff-bounded sub-grid (shared-memory reduction), then scatter the
 * atom's weighted, normalized contribution into the full output grid via
 * atomicAdd. Normalization includes the padding, so only interior atoms deposit their full weight.
 *
 * Both passes visit only the axis-aligned integer bounding box of the atom's
 * cutoff ball rather than striding the whole grid, and keep the `dist_sq <
 * cutoff_sq` test inside, so the set of contributing points is unchanged.
 *
 * The two passes deliberately run over *different* extents. The normalizer
 * covers the buffered grid, which reaches buff_dim points outside the output
 * grid on every face; the scatter covers only [0, dims). An atom near a face is
 * therefore normalized over its whole ball but deposits only the in-grid part of
 * its weight, which is why sum(grid) == sum(weights) holds for interior atoms
 * and not for edge ones. Clip the two boxes separately to preserve that.
 */
template <bool Large, bool Shared = false>
__global__ void frame_interp_global(const float *coords_frame, float *weights_frame,
                                    float *interpolated_frame, int3 dims, const float spacing,
                                    const float cutoff, const float sigma, const int atom_nr,
                                    int normalize_count) {
  // Each block is responsible for one atom
  const int atom_idx = blockIdx.x;
  const int frame_idx = blockIdx.y;
  const int buff_dim = (cutoff + spacing) / spacing;
  const int buff_dims[3] = {dims.x + buff_dim + buff_dim, dims.y + buff_dim + buff_dim,
                            dims.z + buff_dim + buff_dim};
  const int gridpoint_nr = dims.x * dims.y * dims.z;
  const float *coord = coords_frame + (frame_idx * atom_nr + atom_idx) * 3;
  const float cutoff_sq = cutoff * cutoff;
  const float weight = weights_frame[frame_idx * atom_nr + atom_idx];
  float *frame_output = interpolated_frame + frame_idx * gridpoint_nr;

  if (coord[0] == DEFAULT_COORD_PLACEHOLDER && coord[1] == DEFAULT_COORD_PLACEHOLDER &&
      coord[2] == DEFAULT_COORD_PLACEHOLDER) {
    return;
  }
  extern __shared__ float smem[];
  const int tid = threadIdx.x;
  const int num_threads = blockDim.x;

  // The first shared launch scales the remaining columns on the device.
  // Subsequent launches receive normalize_count == 0 and only scatter.
  const size_t stride = static_cast<size_t>(atom_nr) * gridDim.y;
  const size_t index = (tid + 1) * stride + frame_idx * atom_nr + atom_idx;
  const bool has_column = Shared && tid + 1 < normalize_count;
  if (weight == 0.0f) {
    // All threads have the same weight. Later channels may still need this atom.
    if (!Shared || normalize_count == 0)
      return;
    if (!__syncthreads_or(has_column && weights_frame[index] != 0.0f))
      return;
  }

  // Index range of the atom's cutoff ball along each axis, before clipping.
  // A grid point at integer index i sits at i * spacing, so the ball spans
  // [(c - cutoff) / spacing, (c + cutoff) / spacing].
  const int ball_lo[3] = {static_cast<int>(ceilf((coord[0] - cutoff) / spacing)),
                          static_cast<int>(ceilf((coord[1] - cutoff) / spacing)),
                          static_cast<int>(ceilf((coord[2] - cutoff) / spacing))};
  const int ball_hi[3] = {static_cast<int>(floorf((coord[0] + cutoff) / spacing)),
                          static_cast<int>(floorf((coord[1] + cutoff) / spacing)),
                          static_cast<int>(floorf((coord[2] + cutoff) / spacing))};

  const auto distance_sq = [&](int x, int y, int z) {
    const float grid_x = x * spacing;
    const float grid_y = y * spacing;
    const float grid_z = z * spacing;

    // Use identical rounding in both passes. Hoisting
    // dz * dz as a separately rounded product can change cutoff membership.
    const float dx = coord[0] - grid_x;
    const float dy = coord[1] - grid_y;
    const float dz = coord[2] - grid_z;
    return __fmaf_rn(dz, dz, __fmaf_rn(dx, dx, dy * dy));
  };

  float inv_sum = weight;
  if (!Shared || normalize_count > 0) {
    float local_sum = 0.0f;
    // The buffered lattice and C-contiguous output share axis order (x, y, z).
    const int nlo_x = max(ball_lo[0], -buff_dim);
    const int nhi_x = min(ball_hi[0], buff_dims[0] - buff_dim - 1);
    const int nlo_y = max(ball_lo[1], -buff_dim);
    const int nhi_y = min(ball_hi[1], buff_dims[1] - buff_dim - 1);
    const int nlo_z = max(ball_lo[2], -buff_dim);
    const int nhi_z = min(ball_hi[2], buff_dims[2] - buff_dim - 1);

    const int n_nx = nhi_x - nlo_x + 1;
    const int n_ny = nhi_y - nlo_y + 1;
    const int n_nz = nhi_z - nlo_z + 1;
    // Leave headroom for float-rounded ball endpoints and the final block stride.
    const unsigned norm_box_nr =
        (n_nx > 0 && n_ny > 0 && n_nz > 0) ? static_cast<unsigned>(n_nx) * n_ny * n_nz : 0;

    const auto accumulate = [&](int x, int y, int z) {
      const float dist_sq = distance_sq(x, y, z);
      if (dist_sq < cutoff_sq) {
        const float value = gaussian_map_device(sqrt(dist_sq), 0.0f, sigma);
        // Keep both large-box paths rounded like the original single-channel
        // reduction even when fast math would contract the final multiply.
        if constexpr (Large)
          local_sum = __fadd_rn(local_sum, value);
        else
          local_sum += value;
      }
    };

    // When the row width divides the block size, each lane sees just
    // one z coordinate. Decode power-of-two planes with shifts and masks.
    const auto power_of_two = [](int n) { return n > 0 && n <= BLOCK_SIZE && (n & (n - 1)) == 0; };
    if (Large && num_threads == BLOCK_SIZE && power_of_two(n_nz) && power_of_two(n_ny)) {
      const int zbits = __ffs(n_nz) - 1;
      const int plane_bits = zbits + __ffs(n_ny) - 1;
      const int z = nlo_z + (tid & (n_nz - 1));
#pragma unroll 4
      for (unsigned bid = tid; bid < norm_box_nr; bid += BLOCK_SIZE) {
        const int x = nlo_x + static_cast<int>(bid >> plane_bits);
        const int y = nlo_y + static_cast<int>((bid >> zbits) & (n_ny - 1));
        accumulate(x, y, z);
      }
    } else {
      const BoxIndex<Large> norm_idx(n_ny, n_nz, norm_box_nr);
      for (unsigned bid = tid; bid < norm_box_nr; bid += num_threads) {
        const int3 offset = norm_idx.offset(bid);
        accumulate(nlo_x + offset.x, nlo_y + offset.y, nlo_z + offset.z);
      }
    }

    // Preserve the binary reduction tree. Finish in the first warp so the
    // final five steps need no block-wide synchronization.
    smem[tid] = local_sum;
    __syncthreads();
    for (int stride = num_threads / 2; stride > 32; stride >>= 1) {
      if (tid < stride)
        smem[tid] += smem[tid + stride];
      __syncthreads();
    }
    if (tid < 32) {
      float sum = smem[tid] + smem[tid + 32];
      for (int delta = 16; delta; delta >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, delta);
      if (tid == 0)
        smem[0] = sum;
    }
    __syncthreads();
    const float total_sum = smem[0];
    // Each lane owns one later channel for this atom. Only the private
    // device copy is modified. Subsequent scatters run in the same stream.
    if (has_column) {
      float &next = weights_frame[index];
      if (next != 0.0f)
        next = total_sum == 0.0f ? 0.0f : next / total_sum;
    }
    if (total_sum == 0.0f || weight == 0.0f)
      return;
    inv_sum = weight / total_sum;
  }

  // Scatter pass, over the output grid only: the ball clipped to [0, dims).
  const int slo_x = max(ball_lo[0], 0);
  const int shi_x = min(ball_hi[0], dims.x - 1);
  const int slo_y = max(ball_lo[1], 0);
  const int shi_y = min(ball_hi[1], dims.y - 1);
  const int slo_z = max(ball_lo[2], 0);
  const int shi_z = min(ball_hi[2], dims.z - 1);

  const int s_nx = shi_x - slo_x + 1;
  const int s_ny = shi_y - slo_y + 1;
  const int s_nz = shi_z - slo_z + 1;
  const int scatter_box_nr = (s_nx > 0 && s_ny > 0 && s_nz > 0) ? s_nx * s_ny * s_nz : 0;

  const BoxIndex<Large> scatter_idx(s_ny, s_nz, scatter_box_nr);

  // Expose independent distance and address calculations across scatter iterations.
#pragma unroll(Large ? 4 : 1)
  for (unsigned bid = tid; bid < static_cast<unsigned>(scatter_box_nr); bid += num_threads) {
    const int3 offset = scatter_idx.offset(bid);
    const int x = slo_x + offset.x;
    const int y = slo_y + offset.y;
    const int z = slo_z + offset.z;

    const float dist_sq = distance_sq(x, y, z);
    if (dist_sq < cutoff_sq) {
      const int gid = (x * dims.y + y) * dims.z + z;
      atomicAdd(frame_output + gid, gaussian_map_device(sqrt(dist_sq), 0.0f, sigma) * inv_sum);
    }
  }
}


static void launch_frame_interp(const float *coords, float *weights, float *output, int3 dims,
                                float spacing, float cutoff, float sigma, int atoms, int frames,
                                cudaStream_t stream, int normalize_count = 1) {
  const dim3 blocks(atoms, frames);
  // Radius <= two steps gives at most 5^3 candidates. Starting with
  // 64 threads pairs offsets 64 apart just as the 256-thread tree does
  // after its initial additions of zero.
  static_assert(BLOCK_SIZE == 256);
  const int threads = cutoff <= 2 * spacing ? 64 : BLOCK_SIZE;
  // Amortize reciprocal setup only for boxes spanning several block iterations.
  const bool large = cutoff >= 6 * spacing;
  if (large && normalize_count != 1)
    frame_interp_global<true, true><<<blocks, threads, threads * sizeof(float), stream>>>(
        coords, weights, output, dims, spacing, cutoff, sigma, atoms, normalize_count);
  else if (large)
    frame_interp_global<true><<<blocks, threads, threads * sizeof(float), stream>>>(
        coords, weights, output, dims, spacing, cutoff, sigma, atoms, normalize_count);
  else
    frame_interp_global<false><<<blocks, threads, threads * sizeof(float), stream>>>(
        coords, weights, output, dims, spacing, cutoff, sigma, atoms, 1);
}

/**
 * @brief CPU reference implementation of single-frame Gaussian voxelization.
 *
 * For each atom, loops over grid points within cutoff, accumulates the Gaussian
 * density, normalises by the total density, and writes the weighted density into
 * the output grid. Used for validation in the compiled extension.
 */
void voxelize_host_cpu(float *interpolated, const float *coord, const float *weight,
                       const int *dims, const float spacing, const int atom_nr, const float cutoff,
                       const float sigma) {
  const int padding = static_cast<int>((cutoff + spacing) / spacing);
  const float cutoff_sq = cutoff * cutoff;
  for (int atom = 0; atom < atom_nr; ++atom) {
    const float *c = coord + 3 * atom;
    if (weight[atom] == 0 ||
        (c[0] == DEFAULT_COORD_PLACEHOLDER && c[1] == DEFAULT_COORD_PLACEHOLDER &&
         c[2] == DEFAULT_COORD_PLACEHOLDER))
      continue;

    // Normalize on the padded lattice, then scatter only inside the output.
    int lo[3], hi[3];
    for (int a = 0; a < 3; ++a) {
      lo[a] = std::max(-padding, static_cast<int>(ceilf((c[a] - cutoff) / spacing)));
      hi[a] = std::min(dims[a] + padding - 1, static_cast<int>(floorf((c[a] + cutoff) / spacing)));
    }
    float total = 0;
    for (int pass = 0; pass < 2; ++pass) {
      if (pass == 1) {
        if (total == 0)
          break;
        for (int a = 0; a < 3; ++a) {
          lo[a] = std::max(lo[a], 0);
          hi[a] = std::min(hi[a], dims[a] - 1);
        }
      }
      for (int x = lo[0]; x <= hi[0]; ++x)
        for (int y = lo[1]; y <= hi[1]; ++y)
          for (int z = lo[2]; z <= hi[2]; ++z) {
            const float dx = c[0] - x * spacing, dy = c[1] - y * spacing, dz = c[2] - z * spacing;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= cutoff_sq)
              continue;
            const float value = gaussian_map(std::sqrt(d2), 0.0, sigma);
            if (pass == 0)
              total += value;
            else
              interpolated[(x * dims[1] + y) * dims[2] + z] += weight[atom] * value / total;
          }
    }
  }
}


/**
 * @brief Older GPU voxelization path kept for comparison (not used by commands).
 *
 * For each atom, runs a full-grid per-atom kernel followed by a separate
 * reduction, normalisation, and accumulation step. Slower than frame_interp_global
 * but useful as a correctness/performance baseline.
 */
void _voxelize_host_old(float *interpolated, const float *coord, const float *weight,
                        const int *dims, const float spacing, const int atom_nr, const float cutoff,
                        const float sigma) {
  unsigned int gridpoint_nr = dims[0] * dims[1] * dims[2];
  unsigned int grid_size = (gridpoint_nr + BLOCK_SIZE - 1) / BLOCK_SIZE;
  float _partial_sums[grid_size];

  float *coord_gpu;
  CUDA_CHECK(cudaMalloc(&coord_gpu, atom_nr * 3 * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(coord_gpu, coord, atom_nr * 3 * sizeof(float), cudaMemcpyHostToDevice));
  float *tmp_interp_gpu;
  CUDA_CHECK(cudaMalloc(&tmp_interp_gpu, gridpoint_nr * sizeof(float)));
  CUDA_CHECK(cudaMemset(tmp_interp_gpu, 0, gridpoint_nr * sizeof(float)));
  float *interp_gpu;
  CUDA_CHECK(cudaMalloc(&interp_gpu, gridpoint_nr * sizeof(float)));
  CUDA_CHECK(cudaMemset(interp_gpu, 0, gridpoint_nr * sizeof(float)));
  float *partial_sums;
  CUDA_CHECK(cudaMalloc(&partial_sums, grid_size * sizeof(float)));
  int3 dims3 = make_int3(dims[0], dims[1], dims[2]);

  for (int atm_idx = 0; atm_idx < atom_nr; ++atm_idx) {
    // Copy the coordinates of the atom to the GPU and do interpolation on this atom
    int offset = atm_idx * 3;

    // Skip the padded coordinates (all coordinates are DEFAULT_COORD_PLACEHOLDER) and zero weights
    if (coord[offset] == DEFAULT_COORD_PLACEHOLDER &&
        coord[offset + 1] == DEFAULT_COORD_PLACEHOLDER &&
        coord[offset + 2] == DEFAULT_COORD_PLACEHOLDER) {
      continue;
    }

    if (weight[atm_idx] == 0.0f) {
      // Skip the voxelization if the weight is 0
      continue;
    }

    coordi_interp_global<<<grid_size, BLOCK_SIZE>>>(coord_gpu + offset, tmp_interp_gpu, dims3,
                                                    spacing, cutoff, sigma);
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaDeviceSynchronize());

    // Perform the sum reduction on the GPU and sum them up
    sum_reduction_global<<<grid_size, BLOCK_SIZE>>>(tmp_interp_gpu, partial_sums, gridpoint_nr);
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaDeviceSynchronize());
    float tmp_sum = 0.0f;
    CUDA_CHECK(
        cudaMemcpy(_partial_sums, partial_sums, grid_size * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < grid_size; ++i)
      tmp_sum += _partial_sums[i];

    // Normalize the temporary array
    if (tmp_sum != 0) {
      normalize_array_global<<<grid_size, BLOCK_SIZE>>>(tmp_interp_gpu, tmp_sum, weight[atm_idx],
                                                        gridpoint_nr);
      CUDA_CHECK_KERNEL();
      CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Add the interpolated GPU array to the output array
    voxel_addition_global<<<grid_size, BLOCK_SIZE>>>(interp_gpu, tmp_interp_gpu, gridpoint_nr);
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  // Copy the interpolated array to the host
  CUDA_CHECK(
      cudaMemcpy(interpolated, interp_gpu, gridpoint_nr * sizeof(float), cudaMemcpyDeviceToHost));

  // Free the GPU memory
  CUDA_CHECK(cudaFree(coord_gpu));
  CUDA_CHECK(cudaFree(tmp_interp_gpu));
  CUDA_CHECK(cudaFree(interp_gpu));
  CUDA_CHECK(cudaFree(partial_sums));
}


namespace {
// Own only per-call allocations. Context buffers and DLPack destinations are borrowed.
struct FreeScratch {
  void operator()(float *ptr) const noexcept {
    // Cleanup during unwinding must not mask the original CUDA failure.
    (void)cudaFree(ptr);
  }
};

using ScratchBuffer = std::unique_ptr<float, FreeScratch>;

float *allocate_scratch(ScratchBuffer &owner, size_t count) {
  float *ptr = nullptr;
  CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(float)));
  owner.reset(ptr);
  return ptr;
}
} // namespace

/**
 * @brief GPU entry point for single-frame Gaussian density voxelization.
 *
 * Uploads coordinates, weights, and grid dimensions to the GPU, launches
 * frame_interp_global with one block per atom, and copies the resulting grid
 * back to host memory. Uses the global DeviceContext when active.
 */
void voxelize_host(float *interpolated, const float *coord, const float *weight, const int *dims,
                   const float spacing, const int atom_nr, const float cutoff, const float sigma) {
  unsigned int gridpoint_nr = dims[0] * dims[1] * dims[2];

  DeviceContext *ctx = get_global_device_context();
  const bool use_ctx = ctx && ctx->valid();
  cudaStream_t stream = use_ctx ? ctx->stream() : 0;

  ScratchBuffer coords, weights, grid;
  float *coord_gpu;
  float *weight_gpu;
  float *tmp_voxel_gpu;
  if (use_ctx) {
    coord_gpu = ctx->get_buffer_f(atom_nr * 3, static_cast<size_t>(BufferSlot::COORDS));
    weight_gpu = ctx->get_buffer_f(atom_nr, static_cast<size_t>(BufferSlot::WEIGHTS));
    tmp_voxel_gpu = ctx->get_buffer_f(gridpoint_nr, static_cast<size_t>(BufferSlot::OUTPUT_GRID));
  } else {
    coord_gpu = allocate_scratch(coords, atom_nr * 3);
    weight_gpu = allocate_scratch(weights, atom_nr);
    tmp_voxel_gpu = allocate_scratch(grid, gridpoint_nr);
  }

  copy_h2d_async(ctx, coord_gpu, coord, atom_nr * 3 * sizeof(float), BufferSlot::COORDS, stream);
  copy_h2d_async(ctx, weight_gpu, weight, atom_nr * sizeof(float), BufferSlot::WEIGHTS, stream);
  int3 dims3 = make_int3(dims[0], dims[1], dims[2]);
  CUDA_CHECK(cudaMemsetAsync(tmp_voxel_gpu, 0.0f, gridpoint_nr * sizeof(float), stream));

  if (atom_nr > 0) {
    launch_frame_interp(coord_gpu, weight_gpu, tmp_voxel_gpu, dims3, spacing, cutoff, sigma,
                        atom_nr, 1, stream);
    CUDA_CHECK_KERNEL();
  }
  CUDA_CHECK(cudaMemcpyAsync(interpolated, tmp_voxel_gpu, gridpoint_nr * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));

  if (use_ctx) {
    if (!ctx->pending())
      ctx->synchronize();
  } else {
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(coords.release()));
    CUDA_CHECK(cudaFree(weights.release()));
    CUDA_CHECK(cudaFree(grid.release()));
  }
}


/**
 * @brief GPU entry point for trajectory density flow with frame aggregation.
 *
 * Voxelizes every frame of a trajectory into a (frame_nr, grid_points) buffer,
 * then reduces the frame dimension with gridwise_aggregation_global according
 * to type_agg (mean, std-dev, ...). The final aggregated grid is copied back to
 * the host. Uses the global DeviceContext when active.
 *
 * @param voxelize_dynamics Host output buffer of size grid_points.
 * @param coord Host coordinates with shape (frame_nr, atom_nr, 3).
 * @param weight Host weights with shape (frame_nr, atom_nr).
 * @param dims Grid dimensions [x, y, z].
 * @param spacing Grid spacing.
 * @param frame_nr Number of frames.
 * @param atom_nr Number of atoms per frame.
 * @param cutoff Cutoff distance for the Gaussian kernel.
 * @param sigma Width of the Gaussian kernel.
 * @param type_agg Aggregation type (see constants.h).
 */
void trajectory_voxelization_host(float *voxelize_dynamics, const float *coord, const float *weight,
                                  const int *dims, const float spacing, const int frame_nr,
                                  const int atom_nr, const float cutoff, const float sigma,
                                  const int type_agg, int channels, int device_rows) {
  check_frame_count(frame_nr);
  const unsigned int gridpoint_nr = dims[0] * dims[1] * dims[2];
  const unsigned int grid_size = (gridpoint_nr + BLOCK_SIZE - 1) / BLOCK_SIZE;

  const size_t stride = static_cast<size_t>(frame_nr) * atom_nr;
  const size_t weight_count = stride * channels;
  const size_t output_count = static_cast<size_t>(gridpoint_nr) * channels;
  DeviceContext *ctx = get_global_device_context();
  const bool use_ctx = ctx && ctx->valid();
  cudaStream_t stream = use_ctx ? ctx->stream() : 0;

  ScratchBuffer coords, weights, grid, dynamics;
  float *coord_gpu;
  float *weight_gpu;
  float *tmp_voxel_gpu = nullptr;
  float *voxelize_dynamics_gpu;

  if (use_ctx) {
    coord_gpu = ctx->get_buffer_f(static_cast<size_t>(frame_nr) * atom_nr * 3,
                                  static_cast<size_t>(BufferSlot::COORDS));
    weight_gpu = ctx->get_buffer_f(weight_count, static_cast<size_t>(BufferSlot::WEIGHTS));
    if (!device_rows)
      tmp_voxel_gpu = ctx->get_buffer_f(output_count, static_cast<size_t>(BufferSlot::TMP_GRID));
    voxelize_dynamics_gpu = ctx->get_buffer_f(static_cast<size_t>(frame_nr) * gridpoint_nr,
                                              static_cast<size_t>(BufferSlot::TRAJ_DYNAMICS));
  } else {
    coord_gpu = allocate_scratch(coords, frame_nr * atom_nr * 3);
    weight_gpu = allocate_scratch(weights, weight_count);
    if (!device_rows)
      tmp_voxel_gpu = allocate_scratch(grid, output_count);
    voxelize_dynamics_gpu = allocate_scratch(dynamics, frame_nr * gridpoint_nr);
  }

  copy_h2d_async(ctx, coord_gpu, coord, frame_nr * atom_nr * 3 * sizeof(float), BufferSlot::COORDS,
                 stream);
  copy_h2d_async(ctx, weight_gpu, weight, weight_count * sizeof(float), BufferSlot::WEIGHTS,
                 stream);
  int3 dims3 = make_int3(dims[0], dims[1], dims[2]);
  // Reuse frame scratch in stream order. Device output points to one row
  // of the first channel in a contiguous [channels, rows, x, y, z] batch.
  for (int c = 0; c < channels; ++c) {
    const size_t offset = static_cast<size_t>(c) * gridpoint_nr;
    auto *output = device_rows ? voxelize_dynamics + offset * device_rows : tmp_voxel_gpu + offset;
    CUDA_CHECK(
        cudaMemsetAsync(voxelize_dynamics_gpu, 0, frame_nr * gridpoint_nr * sizeof(float), stream));

    if (atom_nr > 0) {
      // Share the buffered Gaussian sum, but keep a single frame scratch grid.
      // Each later channel needs a distinct thread in the first block.
      const bool share = channels >= 4 && channels <= BLOCK_SIZE;
      const int normalize_count = share ? (c == 0 ? channels : 0) : 1;
      launch_frame_interp(coord_gpu, weight_gpu + c * stride, voxelize_dynamics_gpu, dims3, spacing,
                          cutoff, sigma, atom_nr, frame_nr, stream, normalize_count);
    }
    CUDA_CHECK_KERNEL();

    // Aggregate the frames into the selected destination.
    CUDA_CHECK(cudaMemsetAsync(output, 0, gridpoint_nr * sizeof(float), stream));
    gridwise_aggregation_global<<<grid_size, BLOCK_SIZE, 0, stream>>>(
        voxelize_dynamics_gpu, output, frame_nr, gridpoint_nr, type_agg);
    CUDA_CHECK_KERNEL();
  }
  if (!device_rows)
    CUDA_CHECK(cudaMemcpyAsync(voxelize_dynamics, tmp_voxel_gpu, output_count * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));

  if (use_ctx) {
    if (device_rows || !ctx->pending())
      ctx->synchronize();
  } else {
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(coords.release()));
    CUDA_CHECK(cudaFree(weights.release()));
    if (!device_rows)
      CUDA_CHECK(cudaFree(grid.release()));
    CUDA_CHECK(cudaFree(dynamics.release()));
  }
}

/**
 * @brief In-place single-frame Gaussian density voxelization into a GPU buffer.
 *
 * Writes the voxelized grid directly into the caller-provided CUDA pointer
 * `output`. Input buffers are taken from the DeviceContext when active. The
 * function synchronizes before returning so the output is safe to read.
 */
void voxelize_host_into(float *output, const float *coord, const float *weight, const int *dims,
                        const float spacing, const int atom_nr, const float cutoff,
                        const float sigma) {
  const unsigned int gridpoint_nr = dims[0] * dims[1] * dims[2];

  DeviceContext *ctx = get_global_device_context();
  const bool use_ctx = ctx && ctx->valid();
  cudaStream_t stream = use_ctx ? ctx->stream() : 0;

  ScratchBuffer coords, weights;
  float *coord_gpu;
  float *weight_gpu;

  if (use_ctx) {
    coord_gpu = ctx->get_buffer_f(atom_nr * 3, static_cast<size_t>(BufferSlot::COORDS));
    weight_gpu = ctx->get_buffer_f(atom_nr, static_cast<size_t>(BufferSlot::WEIGHTS));
  } else {
    coord_gpu = allocate_scratch(coords, atom_nr * 3);
    weight_gpu = allocate_scratch(weights, atom_nr);
  }

  CUDA_CHECK(cudaMemcpyAsync(coord_gpu, coord, atom_nr * 3 * sizeof(float), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(
      cudaMemcpyAsync(weight_gpu, weight, atom_nr * sizeof(float), cudaMemcpyHostToDevice, stream));
  int3 dims3 = make_int3(dims[0], dims[1], dims[2]);
  CUDA_CHECK(cudaMemsetAsync(output, 0.0f, gridpoint_nr * sizeof(float), stream));

  if (atom_nr > 0)
    launch_frame_interp(coord_gpu, weight_gpu, output, dims3, spacing, cutoff, sigma, atom_nr, 1,
                        stream);
  CUDA_CHECK_KERNEL();

  if (use_ctx) {
    ctx->synchronize();
  } else {
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(coords.release()));
    CUDA_CHECK(cudaFree(weights.release()));
  }
}


/**
 * @brief In-place trajectory density flow into a caller-provided GPU buffer.
 *
 * Voxelizes every frame of the trajectory into its own slice of a temporary
 * device buffer, then aggregates across frames and writes the final grid into
 * `output`. Input buffers are taken from the DeviceContext when active.
 */
void trajectory_voxelization_host_into(float *output, const float *coord, const float *weight,
                                       const int *dims, const float spacing, const int frame_nr,
                                       const int atom_nr, const float cutoff, const float sigma,
                                       const int type_agg) {
  check_frame_count(frame_nr);
  const unsigned int gridpoint_nr = dims[0] * dims[1] * dims[2];
  const unsigned int grid_size = (gridpoint_nr + BLOCK_SIZE - 1) / BLOCK_SIZE;

  DeviceContext *ctx = get_global_device_context();
  const bool use_ctx = ctx && ctx->valid();
  cudaStream_t stream = use_ctx ? ctx->stream() : 0;

  ScratchBuffer coords, weights, dynamics;
  float *coord_gpu;
  float *weight_gpu;
  float *voxelize_dynamics_gpu;

  if (use_ctx) {
    coord_gpu = ctx->get_buffer_f(static_cast<size_t>(frame_nr) * atom_nr * 3,
                                  static_cast<size_t>(BufferSlot::COORDS));
    weight_gpu = ctx->get_buffer_f(static_cast<size_t>(frame_nr) * atom_nr,
                                   static_cast<size_t>(BufferSlot::WEIGHTS));
    voxelize_dynamics_gpu = ctx->get_buffer_f(static_cast<size_t>(frame_nr) * gridpoint_nr,
                                              static_cast<size_t>(BufferSlot::TRAJ_DYNAMICS));
  } else {
    coord_gpu = allocate_scratch(coords, frame_nr * atom_nr * 3);
    weight_gpu = allocate_scratch(weights, frame_nr * atom_nr);
    voxelize_dynamics_gpu = allocate_scratch(dynamics, frame_nr * gridpoint_nr);
  }

  CUDA_CHECK(cudaMemcpyAsync(coord_gpu, coord, frame_nr * atom_nr * 3 * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(weight_gpu, weight, frame_nr * atom_nr * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  int3 dims3 = make_int3(dims[0], dims[1], dims[2]);
  CUDA_CHECK(
      cudaMemsetAsync(voxelize_dynamics_gpu, 0, frame_nr * gridpoint_nr * sizeof(float), stream));

  // Process every frame in one launch; blockIdx.y selects the frame. Looping
  // here instead would issue frame_nr tiny grids that neither fill the device
  // nor amortise the launch cost.
  if (atom_nr > 0 && frame_nr > 0)
    launch_frame_interp(coord_gpu, weight_gpu, voxelize_dynamics_gpu, dims3, spacing, cutoff, sigma,
                        atom_nr, frame_nr, stream);
  CUDA_CHECK_KERNEL();

  gridwise_aggregation_global<<<grid_size, BLOCK_SIZE, 0, stream>>>(
      voxelize_dynamics_gpu, output, frame_nr, gridpoint_nr, type_agg);
  CUDA_CHECK_KERNEL();

  if (use_ctx) {
    ctx->synchronize();
  } else {
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(coords.release()));
    CUDA_CHECK(cudaFree(weights.release()));
    CUDA_CHECK(cudaFree(dynamics.release()));
  }
}


/**
 * @brief CPU reference for trajectory density flow (serial, for comparison only).
 *
 * Repeatedly calls voxelize_host_cpu for each frame, accumulating densities in
 * the output buffer. Intended as a correctness/performance baseline.
 */
void trajectory_voxelization_host_cpu(float *voxelize_dynamics, const float *coord,
                                      const float *weight, const int *dims, const float spacing,
                                      const int frame_nr, const int atom_nr, const float cutoff,
                                      const float sigma, const int type_agg) {
  for (int frame_idx = 0; frame_idx < frame_nr; ++frame_idx) {
    voxelize_host_cpu(voxelize_dynamics, coord + frame_idx * atom_nr * 3,
                      weight + frame_idx * atom_nr, dims, spacing, atom_nr, cutoff, sigma);
  }
}
