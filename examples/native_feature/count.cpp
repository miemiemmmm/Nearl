#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <vector>

namespace py = pybind11;
using Weights = py::array_t<float, py::array::c_style | py::array::forcecast>;

static py::array_t<std::int64_t> count(const std::vector<Weights> &channels) {
  py::array_t<std::int64_t> result(channels.size());
  auto *out = result.mutable_data();
  // Keep the arrays alive while the GIL is released. Only raw views cross the boundary.
  struct View {
    const float *data;
    py::ssize_t size;
  };
  std::vector<View> views;
  for (const auto &channel : channels) {
    if (channel.ndim() != 1)
      throw py::value_error("Expected flat weights");
    views.push_back({channel.data(), channel.size()});
  }
  {
    py::gil_scoped_release release;
    for (size_t i = 0; i < views.size(); ++i) {
      std::int64_t total = 0;
      for (py::ssize_t j = 0; j < views[i].size; ++j)
        total += views[i].data[j] != 0;
      out[i] = total;
    }
  }
  return result;
}

PYBIND11_MODULE(_nearl_count, m) { m.def("count", &count); }
