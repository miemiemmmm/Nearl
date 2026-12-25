# Density CUDA Graph experiment

**Decision: keep off main.** A paired 12-system test did not meet the target
of a repeatable 5% reduction in pipeline time. The prototype is disabled by
default. Set NEARL_CUDA_GRAPH=1 to use graph execution for 4–8 batched density
channels with nonempty inputs and an active context. The existing query and
density batching switches still apply. Use a single CUDA consumer.

## Method

Base revision 8716d986. RTX 3070 (sm_86), CUDA 13.2, driver 580.159.03.
Build the extension from this branch. From the repository root run

```bash
export PYTHONPATH=. NEARL_NATIVE_CHEM=1 NEARL_QUERY_THREADS=4
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/cuda_graph.py --repeats 8
python benchmarks/cuda_graph.py --repeats 8 --mixed
python benchmarks/cuda_graph.py --repeats 12 --padded
```

The default dataset is synthetic. Add --dusk PATH for each local MD system
using the multichannel benchmark layout. Use the same optional native
chemistry build for both modes. The driver alternates modes in one process
and reports cold first samples separately from the warm medians. Filesystem
and CUDA process caches are shared. Input loading, feature setup and HDF5
writes are timed. Post-write validation is outside timing. No timing claims
for DLPack, which does not use this path.

The graph contains two clears, interpolation and temporal aggregation per
channel. It reuses the existing buffers in stream order. The context owns
one executable. Changes in frame count, grid dimensions, channel count or
aggregation rebuild it. Buffer growth invalidates captured pointers. Changes
in atom count, spacing, cutoff or sigma update all interpolation nodes.
A fixed shape with unchanged parameters replays directly. Empty inputs use
the existing path. CUDA graph errors discard the plan and propagate to the
caller without retrying a possibly submitted command.

## Results

Eight channels, 33 frames, 80 observers, 8³, float64 input. Sum of 12
per-system median times, eight measurements after one warm-up per mode.
Mixed replaces the last density with a cumulative-weight marching observer.

| Workload | Direct ms | Graph ms | Systems faster | Systems at least 5% faster |
| --- | ---: | ---: | ---: | ---: |
| Density | 1088.86 | 1095.44 | 5/12 | 0/12 |
| Mixed | 1154.04 | 1148.61 | 9/12 | 0/12 |

On one MD system, padding each atom dimension to the next power of two in
Python took 103.04 ms vs 91.67 ms direct and 90.76 ms dynamic. That includes
packing and transfer overhead. A fixed-shape microbenchmark at 10 frames
and 32 atoms improved from 102.28 to 93.04 microseconds per eight-channel
call. It excluded queries and file output.

Separate Nsight Systems node tracing of four density runs including warm-up
showed one instantiation, 320 graph launches and 2,552 kernel parameter
updates. Both modes executed 5,120 kernels and 320 stream synchronizations
and transferred 194.48 MB H2D and 5.24 MB D2H. Traced explicit device
allocations reached 1.46 MB in both modes, excluding internal driver memory.
Profiling itself affects timing. Use the untraced pipeline results above.

## Validation

Graph-on GPU suite excluding visualization: 525 passed, two skipped.
Compute Sanitizer memcheck reported zero errors for the two graph tests.
Nsight confirmed 27 launches and 10 instantiations in the cross-command
invalidation test. Across synthetic and 12 MD systems, both dynamic and
padded HDF5 grids matched direct output at rtol=atol=1e-6 for density and
mixed layouts. The branch has only been exercised on the above CUDA system.
