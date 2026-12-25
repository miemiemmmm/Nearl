"""Feature constructors, property dispatch and native compatibility guards."""

import numpy as np

from .. import constants
from .._feature_types import SUPPORTED_AGGREGATION as SUPPORTED_AGGREGATION
from .._feature_types import SUPPORTED_OBSERVATION as SUPPORTED_OBSERVATION
from ..profiling import annotate
from .atomic import (
    Aromaticity,
    AtomicNumber,
    AtomType,
    Backbone,
    Electronegativity,
    HBondAcceptor,
    HBondDonor,
    HeavyAtom,
    Hybridization,
    Hydrophobicity,
    Mass,
    PartialCharge,
    Ring,
    Selection,
)
from .atomic import (
    Radius as Radius,
)
from .base import SUPPORTED_FEATURES as SUPPORTED_FEATURES
from .base import DynamicFeature, Feature
from .base import crop as crop
from .base import logger as logger
from .density import DensityFlow
from .labels import LabelAffinity, LabelIdentity, LabelPCDT, LabelRMSD
from .labels import LabelStepping as LabelStepping
from .observers import MarchingObservers

__all__ = [
    # Base class
    "Feature",
    # Static Features
    "Aromaticity",
    "AtomType",
    "AtomicNumber",
    "Backbone",
    "Electronegativity",
    "HBondAcceptor",
    "HBondDonor",
    "HeavyAtom",
    "Hybridization",
    "Hydrophobicity",
    "Mass",
    "PartialCharge",
    "Ring",
    "Selection",
    # Dynamic features
    "DensityFlow",
    "DynamicFeature",
    "MarchingObservers",
    # Label-type features
    "LabelAffinity",
    "LabelIdentity",
    "LabelPCDT",
    "LabelRMSD",
    # Other features
    # "VectorizerViewpoint",
    # Function to get properties for dynamic features
    "cache_properties",
]


def cache_properties(trajectory, property_type, **kwargs):
    """
    Compute the requested atomic properties directly from the trajectory.
    Re-implement the previously cached properties in the Feature classes

    Notes
    -----
    .. note::

      **Direct count-based weights**:

      +------------------------+------------------+
      | Property Name          | Property Type    |
      +========================+==================+
      | atomic_id              | int              |
      +------------------------+------------------+
      | residue_id             | int              |
      +------------------------+------------------+

      **Atom properties-based weights**:

      +------------------------+------------------+
      | Property Name          | Property Type    |
      +========================+==================+
      | atomic_number          | int              |
      +------------------------+------------------+
      | hybridization          | int              |
      +------------------------+------------------+
      | mass                   | float            |
      +------------------------+------------------+
      | radius                 | float            |
      +------------------------+------------------+
      | electronegativity      | float            |
      +------------------------+------------------+
      | hydrophobicity         | float            |
      +------------------------+------------------+
      | partial_charge         | float            |
      +------------------------+------------------+
      | uniformed              | float            |
      +------------------------+------------------+
      | heavy_atom             | boolean          |
      +------------------------+------------------+
      | aromaticity            | boolean          |
      +------------------------+------------------+
      | ring                   | boolean          |
      +------------------------+------------------+
      | hbond_donor            | boolean          |
      +------------------------+------------------+
      | hbond_acceptor         | boolean          |
      +------------------------+------------------+
      | sidechainness          | boolean          |
      +------------------------+------------------+
      | backboneness           | boolean          |
      +------------------------+------------------+
      | atom_type              | boolean          |
      +------------------------+------------------+

      The **atom_type** needs the extra argument **element_type** (Atomic number of the element of interest).
    """

    atoms = list(trajectory.top.atoms)
    atom_numbers = np.array([i.atomic_number for i in atoms], dtype=int)
    return _property_weights(
        trajectory, property_type, atom_numbers, None, atoms, kwargs
    )


def _element_weights(table, numbers):
    # Rebuild the small table so user changes to constants remain visible.
    values = np.full(max(table) + 1, np.nan, dtype=np.float32)
    values[list(table)] = list(table.values())
    if numbers.size and (numbers.min() < 0 or numbers.max() >= len(values)):
        return np.array([table[i] for i in numbers], dtype=np.float32)
    weights = values[numbers]
    if np.isnan(weights).any():
        # Missing elements in sparse tables must retain the original KeyError.
        return np.array([table[i] for i in numbers], dtype=np.float32)
    return weights


@annotate("cache.properties", category="cache")
def _property_weights(trajectory, property_type, atom_numbers, resids, atoms, kwargs):
    if atoms is None and property_type in (1, 26, 27):
        atoms = trajectory.top.atoms

    if property_type == 1:
        # Atomic ID
        cached_arr = np.array([i.index for i in atoms], dtype=np.float32)

    elif property_type == 2:
        # Residue ID
        cached_arr = resids if resids is not None else [i.resid for i in atoms]

    elif property_type == 3:
        # Atomic number
        cached_arr = atom_numbers

    elif property_type == 4:
        # Hybridization
        # Directly borrow the Hybridization feature class
        tmp_feat = Hybridization()
        tmp_feat.cache(trajectory)
        cached_arr = tmp_feat.cached_array

    elif property_type == 11:
        # Mass
        cached_arr = _element_weights(constants.ATOMICMASS, atom_numbers)

    elif property_type == 12:
        # Radius
        cached_arr = _element_weights(constants.VDWRADII, atom_numbers)

    elif property_type == 13:
        # Electronegativity
        cached_arr = _element_weights(constants.ELECNEG, atom_numbers)

    elif property_type == 14:
        # Hydrophobicity
        elecnegs = _element_weights(constants.ELECNEG, atom_numbers)
        cached_arr = np.abs(elecnegs - constants.ELECNEG[6])

    elif property_type == 15:
        # Partial charge
        tmp_feat = PartialCharge()
        tmp_feat.cache(trajectory)
        cached_arr = tmp_feat.cached_array

    elif property_type == 16:
        # Manual uniformed weight
        weight_val = kwargs.get("manual_weight", 1)
        cached_arr = np.full(len(atom_numbers), weight_val, dtype=np.float32)

    elif property_type == 21:
        # Heavy atom
        cached_arr = np.full(len(atom_numbers), 0, dtype=np.float32)
        cached_arr[np.where(atom_numbers > 1)] = 1

    elif property_type == 22:
        # Aromaticity
        tmp_feat = Aromaticity()
        tmp_feat.cache(trajectory)
        cached_arr = tmp_feat.cached_array

    elif property_type == 23:
        # Ring
        tmp_feat = Ring()
        tmp_feat.cache(trajectory)
        cached_arr = tmp_feat.cached_array

    elif property_type == 24:
        # HBondDonor
        tmp_feat = HBondDonor()
        tmp_feat.cache(trajectory)
        cached_arr = tmp_feat.cached_array

    elif property_type == 25:
        # HBondAcceptor
        tmp_feat = HBondAcceptor()
        tmp_feat.cache(trajectory)
        cached_arr = tmp_feat.cached_array

    elif property_type == 26:
        # Backboneness
        cached_arr = np.array(
            [1 if i.name in ["C", "O", "CA", "HA", "N", "HN"] else 0 for i in atoms],
            dtype=np.float32,
        )

    elif property_type == 27:
        # Sidechainness
        sidechainness = [
            0 if i.name in ["C", "O", "CA", "HA", "N", "HN"] else 1 for i in atoms
        ]
        cached_arr = np.array(sidechainness, dtype=np.float32)

    elif property_type == 28:
        # Atom type
        # Needs the focus_element to be set in the kwargs
        if "element_type" not in kwargs:
            raise ValueError("The focus element should be set for the atom type")
        focus_element = kwargs["element_type"]
        cached_arr = np.array(
            [1 if i == focus_element else 0 for i in atom_numbers], dtype=np.float32
        )

    return np.array(cached_arr, dtype=np.float32)


# Capture the original implementations before callers can patch these classes.
# _shared may be imported much later, after application setup.
_BUILTIN_QUERIES = {
    cls: cls.query for cls in (DynamicFeature, DensityFlow, MarchingObservers)
}
_BUILTIN_RUNS = {cls: cls.run for cls in _BUILTIN_QUERIES}
_BUILTIN_MEASURE = Feature._measure
_BUILTIN_GRID_RUN = Feature.run
_BUILTIN_DUMP = Feature.dump

_BUILTIN_CACHE_PROPERTIES = cache_properties
_BUILTIN_CACHES = {
    cls: cls.cache
    for cls in tuple(globals().values())
    if isinstance(cls, type) and issubclass(cls, Feature)
}

_BUILTIN_PREPARED_QUERIES = {cls: cls.query for cls in _BUILTIN_CACHES}


def _can_share_topology(channels):
    if cache_properties is not _BUILTIN_CACHE_PROPERTIES:
        return False
    if any(cls.cache is not method for cls, method in _BUILTIN_CACHES.items()):
        return False
    return all(
        type(feat) in _BUILTIN_CACHES
        and "cache" not in vars(feat)
        and not (type(feat) is PartialCharge and feat.charge_type == "external")
        for feat in channels
    )


###############################################################################
# Reporter-Tyep Features (for debugging and testing purposes)
###############################################################################
# class LabelResType(Feature):
#   def __init__(self, restype, byres=True, outshape=(None,), **kwargs):
#     """
#     Report the residue type as the result feature.

#     Notes
#     -----
#     This is the special label-type feature that returns the label based on the residue type.
#     """
#     super().__init__(outshape = outshape, byres=byres, **kwargs)
#     self.restype = restype

#   def query(self, topology, frames, focus):
#     """
#     When querying the single-residue types, the topology and frames has to be cropped to the focused residue (COG of the residue).
#     Hence only the cropped residues will be retured.
#     """
#     if frames.shape.__len__() == 3:
#       frames = frames[self.frame_offset]
#     returned, _ = super().query(topology, frames, focus)
#     resnames = [i.name for i in topology.residues]
#     resids = [i.resid for i in topology.atoms]

#     final_resname = ""
#     processed = []
#     for i in range(len(returned)):
#       if returned[i] and resids[i] not in processed:
#         final_resname += resnames[resids[i]]
#         processed.append(resids[i])
#     return (final_resname, )

#   def run(self, resname):
#     """
#     Look up the residue name in the dictionary and return its label
#     """
#     if self.restype == "single" and resname in constants.RES2LAB:
#       retval = constants.RES2LAB[resname]
#     elif self.restype == "single" and resname not in constants.RES2LAB:
#       log(f"DEBUG: The residue type {resname} is not recognized, there might be some problem in the trajectory cropping")
#       retval = 0
#     elif self.restype == "dual" and resname in constants.RES2LAB_DUAL:
#       retval = constants.RES2LAB_DUAL[resname]
#     elif self.restype == "dual" and resname not in constants.RES2LAB_DUAL:
#       log(f"DEBUG: The residue type {resname} is not recognized, there might be some problem in the trajectory cropping")
#       retval = 0
#     return retval


# class Coords(Feature):
#   """
#   Report the coordinates as the result feature.
#   """
#   def __init__(self, **kwargs):
#     super().__init__(outshape=(None,4), **kwargs)

#   def query(self, topology, frames, focus):
#     if frames.shape.__len__() == 3:
#       frames = frames[self.frame_offset]
#     idx_inbox, coord_inbox = super().query(topology, frames, focus)
#     nr_atom = np.count_nonzero(idx_inbox)
#     ret = np.full((nr_atom, 4), 0.0, dtype=np.float32)
#     ret[:, :3] = coord_inbox
#     ret[:, 3] = self.atomic_numbers[idx_inbox]
#     return (ret,)

#   def run(self, arr):
#     return arr

#   def dump(self, result):
#     with h5py.File(self.outfile, "r") as f:
#       if self.outkey in f.keys():
#         start_idx = f[self.outkey].shape[0]
#       else:
#         start_idx = 0
#       end_idx = start_idx + result.shape[0]
#     utils.append_hdf_data(self.outfile, f"{self.outkey}_", np.array([[start_idx, end_idx]], dtype=int), dtype=int, maxshape=(None,2), chunks=True, compression="gzip", compression_opts=4)
#     utils.append_hdf_data(self.outfile, self.outkey, np.array(result, dtype=np.float32), dtype=np.float32, maxshape=self.outshape, chunks=True, compression="gzip", compression_opts=4)
