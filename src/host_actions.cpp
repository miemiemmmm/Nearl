#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>
#include <unordered_set>

#include "pybind11/numpy.h"
#include "pybind11/pybind11.h"
#include "query_workers.h"

namespace py = pybind11;

namespace {
using FloatInput = py::array_t<float, py::array::c_style | py::array::forcecast>;
// Coordinates arrive as float64 (pytraj's native dtype); keeping this distinct from
// FloatInput avoids forcing a whole-array cast before the loop even starts.
using DoubleInput = py::array_t<double, py::array::c_style | py::array::forcecast>;
using BoolInput = py::array_t<bool, py::array::c_style | py::array::forcecast>;

/**
 * @brief Boolean mask of which points fall strictly inside an axis-aligned box.
 *
 * @param points: Coordinates, shape (n, 3), float64 (untranslated)
 * @param lower: Per-axis lower bound, shape (3,)
 * @param upper: Per-axis upper bound, shape (3,)
 * @return py::array_t<bool>: True where the point is inside the box, shape (n,)
 */
py::array_t<bool> do_crop_mask(DoubleInput points, FloatInput lower, FloatInput upper) {
  py::buffer_info buf_points = points.request();
  py::buffer_info buf_lower = lower.request();
  py::buffer_info buf_upper = upper.request();

  const py::ssize_t n = buf_points.shape[0];
  const double *p = static_cast<double *>(buf_points.ptr);
  const float *lo = static_cast<float *>(buf_lower.ptr);
  const float *hi = static_cast<float *>(buf_upper.ptr);

  py::array_t<bool> mask(n);
  bool *out = mask.mutable_data();

  {
    py::gil_scoped_release release;
    for (py::ssize_t i = 0; i < n; ++i) {
      const double x = p[i * 3 + 0];
      const double y = p[i * 3 + 1];
      const double z = p[i * 3 + 2];
      out[i] =
          (x > lo[0]) && (x < hi[0]) && (y > lo[1]) && (y < hi[1]) && (z > lo[2]) && (z < hi[2]);
    }
  }
  return mask;
}

/**
 * @brief Gather the atoms selected by `mask` and translate them by `offset`, in one pass.
 *
 * @param points: Coordinates, shape (n, 3), float64
 * @param mask: Boolean selection, shape (n,)
 * @param offset: Per-axis translation, shape (3,)
 * @return py::array_t<float>: Selected, translated coordinates, shape (k, 3)
 */
py::array_t<float> do_gather_translate(DoubleInput points, BoolInput mask, FloatInput offset) {
  py::buffer_info buf_points = points.request();
  py::buffer_info buf_mask = mask.request();
  py::buffer_info buf_offset = offset.request();

  const py::ssize_t n = buf_points.shape[0];
  const double *p = static_cast<double *>(buf_points.ptr);
  const bool *m = static_cast<bool *>(buf_mask.ptr);
  const float *off = static_cast<float *>(buf_offset.ptr);

  py::ssize_t k = 0;
  {
    py::gil_scoped_release release;
    for (py::ssize_t i = 0; i < n; ++i)
      if (m[i])
        ++k;
  }

  py::array_t<float> out_arr({k, static_cast<py::ssize_t>(3)});
  float *out = out_arr.mutable_data();

  {
    py::gil_scoped_release release;
    py::ssize_t j = 0;
    for (py::ssize_t i = 0; i < n; ++i) {
      if (m[i]) {
        out[j * 3 + 0] = static_cast<float>(p[i * 3 + 0]) + off[0];
        out[j * 3 + 1] = static_cast<float>(p[i * 3 + 1]) + off[1];
        out[j * 3 + 2] = static_cast<float>(p[i * 3 + 2]) + off[2];
        ++j;
      }
    }
  }
  return out_arr;
}

/**
 * @brief Crop-result-gather + translate + weight-gather + pad, for every frame of a batch,
 * in one call - instead of the caller invoking this once per frame.
 *
 * @param frame_coords: Coordinates, shape (n_frames, n_atoms, 3), float64
 * @param mask: Boolean selection per frame, shape (n_frames, n_atoms)
 * @param offset: Per-axis translation shared by every frame, shape (3,)
 * @param cached_array: Per-atom weight, shape (n_atoms,)
 * @param max_allowed: Clamp on atoms kept per frame
 * @param default_coord: Padding value for coordinate slots with no atom
 * @return py::tuple: (coords[f, max_atom_nr, 3], weights[f, max_atom_nr], raw_counts[f],
 *   max_atom_nr) - raw_counts is the unclamped per-frame count, kept for the caller's
 *   MAX_ALLOWED_ATOMS-exceeded warning.
 */
py::tuple do_batched_gather(DoubleInput frame_coords, BoolInput mask, FloatInput offset,
                            FloatInput cached_array, const int max_allowed,
                            const float default_coord) {
  py::buffer_info buf_frames = frame_coords.request();
  py::buffer_info buf_mask = mask.request();
  py::buffer_info buf_offset = offset.request();
  py::buffer_info buf_cached = cached_array.request();

  const py::ssize_t n_frames = buf_frames.shape[0];
  const py::ssize_t n_atoms = buf_frames.shape[1];
  const double *frames = static_cast<double *>(buf_frames.ptr);
  const bool *m = static_cast<bool *>(buf_mask.ptr);
  const float *off = static_cast<float *>(buf_offset.ptr);
  const float *cached = static_cast<float *>(buf_cached.ptr);

  std::vector<int> raw_counts(n_frames);
  std::vector<int> counts(n_frames);
  int max_atom_nr = 0;

  {
    py::gil_scoped_release release;
    for (py::ssize_t f = 0; f < n_frames; ++f) {
      int c = 0;
      const bool *mf = m + f * n_atoms;
      for (py::ssize_t a = 0; a < n_atoms; ++a)
        if (mf[a])
          ++c;
      raw_counts[f] = c;
      const int clamped = c < max_allowed ? c : max_allowed;
      counts[f] = clamped;
      if (clamped > max_atom_nr)
        max_atom_nr = clamped;
    }
  }

  py::array_t<float> coords_out(
      {n_frames, static_cast<py::ssize_t>(max_atom_nr), static_cast<py::ssize_t>(3)});
  py::array_t<float> weights_out({n_frames, static_cast<py::ssize_t>(max_atom_nr)});
  py::array_t<int> raw_counts_out(n_frames);

  float *coords_ptr = coords_out.mutable_data();
  float *weights_ptr = weights_out.mutable_data();
  std::copy(raw_counts.begin(), raw_counts.end(), raw_counts_out.mutable_data());

  {
    py::gil_scoped_release release;
    std::fill(coords_ptr, coords_ptr + static_cast<size_t>(n_frames) * max_atom_nr * 3,
              default_coord);
    std::fill(weights_ptr, weights_ptr + static_cast<size_t>(n_frames) * max_atom_nr, 0.0f);

    for (py::ssize_t f = 0; f < n_frames; ++f) {
      const int k = counts[f];
      if (k == 0)
        continue;
      const bool *mf = m + f * n_atoms;
      const double *ff = frames + f * n_atoms * 3;
      float *cf = coords_ptr + static_cast<size_t>(f) * max_atom_nr * 3;
      float *wf = weights_ptr + static_cast<size_t>(f) * max_atom_nr;
      int j = 0;
      for (py::ssize_t a = 0; a < n_atoms; ++a) {
        if (mf[a]) {
          cf[j * 3 + 0] = static_cast<float>(ff[a * 3 + 0]) + off[0];
          cf[j * 3 + 1] = static_cast<float>(ff[a * 3 + 1]) + off[1];
          cf[j * 3 + 2] = static_cast<float>(ff[a * 3 + 2]) + off[2];
          wf[j] = cached[a];
          ++j;
          if (j == k)
            break;
        }
      }
    }
  }

  return py::make_tuple(coords_out, weights_out, raw_counts_out, max_atom_nr);
}

// boxes[o] stores the same float32 lower, upper and translation vectors
// used by crop_mask and batched_gather. Each observer owns its output.
using Residues = py::array_t<py::ssize_t, py::array::c_style | py::array::forcecast>;
py::list query_observers(DoubleInput frames, FloatInput boxes, BoolInput selected,
                         Residues residues, bool byres, FloatInput columns, int cap, float sentinel,
                         QueryWorkers *workers) {
  using Index = py::ssize_t;
  auto xyz = frames.unchecked<3>();
  auto box = boxes.unchecked<3>();
  auto keep = selected.unchecked<1>();
  auto ids = residues.unchecked<1>();
  auto props = columns.unchecked<2>();
  const Index nf = xyz.shape(0), na = xyz.shape(1), nc = props.shape(0);
  if (xyz.shape(2) != 3 || box.shape(1) != 3 || box.shape(2) != 3 || keep.shape(0) != na ||
      ids.shape(0) != na || props.shape(1) != na || nc == 0 || cap < 0)
    throw py::value_error("Inconsistent observer geometry, atom columns or cap");

  // Each (observer, frame) owns its atom list, including any residue expansion.
  // Partition contiguous ranges, preserving the original scan order within a frame.
  const Index observers = box.shape(0);
  if (nf && observers > std::numeric_limits<Index>::max() / nf)
    throw py::value_error("Too many observer frames");
  struct Selection {
    std::vector<Index> atoms;
    Index count = 0;
  };
  std::vector<Selection> selections(nf * observers);
  auto parallel = [&](auto fn) {
    py::gil_scoped_release release;
    auto work = [&](size_t lane, size_t lanes) {
      const auto chunk = selections.size() / lanes;
      const auto extra = selections.size() % lanes;
      const auto first = lane * chunk + std::min(lane, extra);
      const auto last = first + chunk + (lane < extra);
      std::unordered_set<Index> hit;
      for (size_t i = first; i < last; ++i)
        fn(i / nf, i % nf, selections[i], hit);
    };
    if (workers)
      workers->run(work);
    else
      work(0, 1);
  };

  parallel([&](Index o, Index f, Selection &sel, auto &hit) {
    auto append = [&](Index a) {
      if (sel.count++ < cap)
        sel.atoms.push_back(a);
    };
    hit.clear();
    const double lo_x = box(o, 0, 0), lo_y = box(o, 0, 1), lo_z = box(o, 0, 2);
    const double hi_x = box(o, 1, 0), hi_y = box(o, 1, 1), hi_z = box(o, 1, 2);
    if (!na)
      return;
    const bool *mask = keep.data(0);
    const double *points = xyz.data(f, 0, 0);
    for (Index a = 0; a < na; ++a) {
      if (!mask[a])
        continue;
      const double x = points[3 * a], y = points[3 * a + 1], z = points[3 * a + 2];
      if (x > lo_x && x < hi_x && y > lo_y && y < hi_y && z > lo_z && z < hi_z) {
        if (byres)
          hit.insert(ids(a));
        else
          append(a);
      }
    }
    if (byres)
      for (Index a = 0; a < na; ++a)
        if (hit.count(ids(a)))
          append(a);
  });

  // Allocate exact, independently owned arrays under the GIL. Workers borrow
  // only data pointers until the packing barrier, never Python objects.
  struct Output {
    Index width;
    float *coords, *weights;
  };
  py::list result;
  std::vector<Output> outputs;
  for (Index o = 0; o < observers; ++o) {
    Index width = 0;
    py::array_t<Index> counts(nf);
    auto raw = counts.mutable_unchecked<1>();
    for (Index f = 0; f < nf; ++f) {
      const auto &sel = selections[o * nf + f];
      raw(f) = sel.count;
      width = std::max(width, static_cast<Index>(sel.atoms.size()));
    }
    py::array_t<float> coords({nf, width, Index(3)});
    py::array_t<float> weights({nc, nf, width});
    outputs.push_back({width, coords.mutable_data(), weights.mutable_data()});
    result.append(py::make_tuple(coords, weights, counts));
  }
  parallel([&](Index o, Index f, const Selection &sel, auto &) {
    const auto &out = outputs[o];
    for (Index j = 0; j < out.width; ++j) {
      const bool valid = j < static_cast<Index>(sel.atoms.size());
      const Index a = valid ? sel.atoms[j] : 0;
      for (Index d = 0; d < 3; ++d)
        out.coords[(f * out.width + j) * 3 + d] =
            valid ? static_cast<float>(xyz(f, a, d)) + box(o, 2, d) : sentinel;
      for (Index c = 0; c < nc; ++c)
        out.weights[(c * nf + f) * out.width + j] = valid ? props(c, a) : 0.f;
    }
  });
  return result;
}

} // namespace

PYBIND11_MODULE(host_actions, m) {
  py::class_<QueryWorkers>(m, "_QueryWorkers")
      .def(py::init([](int count) {
        py::gil_scoped_release release;
        return std::make_unique<QueryWorkers>(count);
      }))
      .def("close", &QueryWorkers::close, py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("closed", &QueryWorkers::closed)
      .def_property_readonly("size", &QueryWorkers::size);
  m.def("query_observers", &query_observers, py::arg("frames"), py::arg("boxes"),
        py::arg("selected"), py::arg("residues"), py::arg("byres"), py::arg("columns"),
        py::arg("cap"), py::arg("sentinel"), py::arg("workers") = nullptr);
  m.def("crop_mask", &do_crop_mask, py::arg("points"), py::arg("lower"), py::arg("upper"),
        "Boolean mask of which atoms fall inside an axis-aligned box");
  m.def("gather_translate", &do_gather_translate, py::arg("points"), py::arg("mask"),
        py::arg("offset"), "Gather the atoms selected by mask and translate them, in one pass");
  m.def("batched_gather", &do_batched_gather, py::arg("frame_coords"), py::arg("mask"),
        py::arg("offset"), py::arg("cached_array"), py::arg("max_allowed"),
        py::arg("default_coord"),
        "Crop-result-gather + translate + weight-gather + pad for every frame in one call");
}
