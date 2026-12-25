// Optional bridge built against the same Open Babel installation as Python.
// All toolkit operations stay under the GIL, just like the SWIG fallback.
// Neither SWIG pointers nor mutable molecules cross this boundary.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <openbabel/atom.h>
#include <openbabel/mol.h>
#include <climits>

namespace py = pybind11;
namespace ob = OpenBabel;

namespace {
using Index = py::ssize_t;
template <typename T> using Input = py::array_t<T, py::array::c_style | py::array::forcecast>;

py::tuple columns(py::object topology) {
  const auto count = topology.attr("n_atoms").cast<Index>();
  if (count < 0)
    throw py::value_error("Negative atom count");
  py::array_t<Index> ids(count), elements(count);
  // Reuse the attribute names while reading pytraj's Python atom wrappers.
  const py::str residue("resid"), element("atomic_number");
  auto *resids = ids.mutable_data();
  auto *numbers = elements.mutable_data();
  Index i = 0;
  for (auto atom : topology.attr("atoms")) {
    if (i >= count)
      throw py::value_error("Too many topology atoms");
    resids[i] = py::getattr(atom, residue).cast<Index>();
    numbers[i++] = py::getattr(atom, element).cast<Index>();
  }
  if (i != count)
    throw py::value_error("Too few topology atoms");
  return py::make_tuple(ids, elements);
}

py::array_t<float> labels(Input<Index> elements, Input<double> coords, Input<Index> bonds) {
  auto z = elements.unchecked<1>();
  auto xyz = coords.unchecked<2>();
  auto edges = bonds.unchecked<2>();
  const Index n = z.shape(0);
  if (n > INT_MAX || xyz.shape(0) != n || xyz.shape(1) != 3 || edges.shape(1) != 2)
    throw py::value_error("Inconsistent topology geometry");
  for (Index i = 0; i < edges.shape(0); ++i)
    if (edges(i, 0) < 0 || edges(i, 1) < 0 || edges(i, 0) >= n || edges(i, 1) >= n ||
        edges(i, 0) == edges(i, 1))
      throw py::value_error("Invalid bond endpoint");
  ob::OBMol mol;
  mol.BeginModify();
  for (Index i = 0; i < n; ++i) {
    if (z(i) < 0 || z(i) > 118)
      throw py::value_error("Invalid atomic number");
    auto *atom = mol.NewAtom();
    atom->SetAtomicNum(z(i));
    atom->SetVector(xyz(i, 0), xyz(i, 1), xyz(i, 2));
  }
  for (Index i = 0; i < edges.shape(0); ++i)
    mol.AddBond(edges(i, 0) + 1, edges(i, 1) + 1, 1);
  mol.EndModify();
  mol.SetDimension(3);
  mol.PerceiveBondOrders();
  if (mol.NumAtoms() != static_cast<unsigned int>(n))
    throw py::value_error("Open Babel atom count mismatch");
  py::array_t<float> result({Index(5), n});
  auto out = result.mutable_unchecked<2>();
  for (Index i = 0; i < n; ++i) {
    auto *a = mol.GetAtom(i + 1);
    out(0, i) = a->IsAromatic();
    out(1, i) = a->IsInRing();
    out(2, i) = a->GetHyb();
    out(3, i) = a->IsHbondDonor();
    out(4, i) = a->IsHbondAcceptor();
  }
  return result;
}
} // namespace

PYBIND11_MODULE(chem_actions, m) {
  if (ob::OBReleaseVersion() != BABEL_VERSION)
    throw py::import_error("Open Babel library and headers differ");
  m.attr("version") = BABEL_VERSION;
  m.def("columns", &columns);
  m.def("labels", &labels);
}
