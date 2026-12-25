import logging
import os
import time
from contextlib import contextmanager
from threading import get_ident
from typing import ClassVar

import h5py
import numpy as np
import pytraj as pt

from .. import (  # local modules   # local static methods/objects
    commands,
    config,
    constants,
    log,
    utils,
)
from .._feature_types import SUPPORTED_AGGREGATION
from .._feature_types import SUPPORTED_OBSERVATION as SUPPORTED_OBSERVATION
from ..profiling import annotate, nvtx_range

# chemtools pulls in rdkit and openbabel (~110 ms). Only the chemistry-label
# features need it, so it is imported in the five cache() methods that do.

# TODO:
# - Add description of each features in the docstring

logger = logging.getLogger(__name__)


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


# Hardcoded maps in dynamic feature preparation
SUPPORTED_FEATURES = {
    "atomic_id": 1,
    "residue_id": 2,
    "atomic_number": 3,
    "hybridization": 4,
    "mass": 11,
    "radius": 12,
    "electronegativity": 13,
    "hydrophobicity": 14,
    "partial_charge": 15,
    "uniformed": 16,
    "heavy_atom": 21,
    "aromaticity": 22,
    "ring": 23,
    "hbond_donor": 24,
    "hbond_acceptor": 25,
    "backboneness": 26,
    "sidechainness": 27,
    "atom_type": 28,
}


@annotate("query.crop", category="query")
def crop(points, upperbound, padding, spacing, offset):
    """
    Crop the points to the box defined by the center and lengths.

    Parameters
    ----------
    points : np.ndarray
      The untranslated coordinates of the atoms
    upperbound : np.ndarray
      The upperbound of the box
    padding : float
      The padding of the box
    spacing : float
      The spacing of the box for half grid offset
    offset : np.ndarray
      The translation that would center `points` on the box; folded into the
      bounds instead so the (many) untranslated atoms need not be shifted,
      only the (few) atoms that end up in the box.

    Returns
    -------
    mask_inbox : np.ndarray
      The boolean mask of the atoms within the box
    """
    half_spacing = spacing / 2
    lower = np.asarray(-padding - half_spacing - offset, dtype=np.float32)
    upper = np.asarray(upperbound + padding - half_spacing - offset, dtype=np.float32)
    return commands.host_actions.crop_mask(points, lower, upper)


class Feature:
    """
    Base class for the feature generator

    Attributes
    ----------
    dims : np.ndarray
      The dimensions of the grid
    spacing : float
      The spacing of the grid
    lengths : np.ndarray
      The lengths of the grid
    cutoff : float
      The cutoff distance for voxelization or marching observers
    padding : float
      The padding of the box when query the atoms within the grid
    byres : bool
      The boolean flag to get the residues within the bounding box (default is by atoms)
    outfile : str, path-like
      The path of HDF file to store the result features
    outkey : str
      To which key/tag the result features will be dumped
    sigma : float
      The sigma of the Gaussian-based voxelization, applies to static and PDF features

    Methods
    -------
    hook(featurizer)
      Hook the feature generator back to the feature convolutor and obtain necessary attributes from the featurizer
    cache(trajectory)
      Cache the needed weights for each atom in the trajectory for further Feature.query function
    query(topology, frame_coords, focal_point)
      Query the atoms and weights within the bounding box
    run(coords, weights)
      Voxelize the coordinates and weights by default
    dump(result)
      Dump the result feature to an HDF5 file, Feature.outfile and Feature.outkey should be set in its child class (Either via __init__ or hook function)

    Notes
    -----
    The input and the output of the query, run and dump function should be chained together.

    """

    # Individual parameters
    # - outshape: The shape of the output array
    # - force_recache: The boolean flag to force recache the weights

    # Only active producers own entries. Direct cache() calls must observe
    # same-size edits to custom topologies, even when object identity is stable.
    _topology_cache: ClassVar[dict] = {}

    @staticmethod
    @contextmanager
    def _cache_scope(enabled=True):
        """Share columns within one synchronous producer pass per thread."""
        key = get_ident()
        previous = Feature._topology_cache.pop(key, None)
        if enabled:
            Feature._topology_cache[key] = {}
        try:
            yield
        finally:
            Feature._topology_cache.pop(key, None)
            if previous is not None:
                Feature._topology_cache[key] = previous

    # Accumulated GPU busy time (dispatch-to-collection window), shared across all features.
    gpu_busy_seconds = 0.0
    gpu_busy_capture = True

    def __init__(
        self,
        dims=None,
        spacing=None,
        outfile=None,
        outkey=None,
        cutoff=None,
        sigma=None,
        padding=None,
        byres=None,
        outshape=None,
        force_recache=None,
        selection=None,
        translate="origin",
        frame_offset=None,
        **kwargs,
    ):
        # Fundamental variables need setter callback
        self.__dims = None
        self.__spacing = None
        if dims is not None:
            self.dims = dims
        if spacing is not None:
            self.spacing = spacing
        self.__center = None
        self.__center_offset = None
        self.__lengths = None
        self.__padding = padding  # cutoff if padding is None else padding
        if padding is not None:
            self.padding = padding

        # General variables for featurization process
        self.cutoff = cutoff
        self.sigma = sigma
        self.outfile = outfile
        self.byres = byres
        self.cached_array = None
        self.__frame_offset = frame_offset

        # To be used in .query() function
        self.selection = selection
        self.selected = None
        self.classname = self.__class__.__name__
        self.force_recache = force_recache is not None
        if self.force_recache:
            log(f"{self.classname}: Forcing recache the weights")
        self.translate = translate
        if self.translate == "center":
            log(
                f"{self.classname}: Will translate the coordinates of focused substructure to center of the bounding box. "
            )
        elif self.translate == "origin":
            log(
                f"{self.classname}: Will translate the coordinates of focused substructure to align the origin of the bounding box. "
            )
        else:
            logger.warning(
                f"{self.classname}: The translate parameter is not recognized. "
            )

        # To be used in .dump() function
        self.outkey = outkey  # Has to be specific to the feature
        self.outshape = outshape
        self.hdf_compress_level = kwargs.get("hdf_compress_level", 0)
        self.hdf_dump_opts = {}

        # Persistent HDF5 file handle, opened lazily on first dump() and closed
        # via close(). Reusing a single handle avoids repeated open/close overhead.
        self._hdf = None
        self._dataset = None

        self.PARAMSPACE = {
            "dims": self.dims,
            "spacing": self.spacing,
            "cutoff": self.cutoff,
            "sigma": self.sigma,
            "outfile": self.outfile,
            "padding": self.padding,
            "byres": self.byres,
            "selection": self.selection,
            "translate": self.translate,
            "force_recache": self.force_recache,
            "outshape": self.outshape,
            "HDF_OPTS": self.hdf_dump_opts,
        }

    def __str__(self, detailed=False):
        ret_str = f"{self.classname} "
        if detailed:
            keys = list(self.PARAMSPACE.keys())
            for k, val in self.PARAMSPACE.items():
                if k == keys[-1]:
                    ret_str += f"{k}:{val}"
                else:
                    ret_str += f"{k}:{val}|"
        else:
            ret_str += f"<dims:{self.dims}|lengths:{self.__lengths}|spacing:{self.spacing}|cutoff:{self.cutoff}|sigma:{self.sigma}|selection:{self.selection}>"
        return ret_str

    @property
    def params(self):
        """
        Obtain the parameters of the feature object
        """
        return self.PARAMSPACE

    @property
    def dims(self):
        """
        Dimensions of the 3D grid
        """
        return self.__dims

    @dims.setter
    def dims(self, value):
        if isinstance(value, (int, float, np.int64, np.float64, np.int32, np.float32)):
            self.__dims = np.array([int(value), int(value), int(value)])
        elif isinstance(value, (list, tuple, np.ndarray)):
            self.__dims = np.array([int(i) for i in value][:3])
        else:
            logger.warning(
                f"{self.classname} The dimension should be a number, list, tuple or a numpy array, not {type(value)}"
            )
            self.__dims = None
        if self.__spacing is not None:
            self.__center = self.lengths / 2
            self.__center_offset = self.__center - self.__spacing / 2
        if self.__dims is not None and self.__spacing is not None:
            self.__lengths = np.array(self.dims * self.__spacing, dtype=np.float32)

    @property
    def spacing(self):
        """
        The spacing (resolution) of the 3D grid
        """
        return self.__spacing

    @spacing.setter
    def spacing(self, value):
        if isinstance(value, (int, float, np.int64, np.float64, np.int32, np.float32)):
            self.__spacing = float(value)
        else:
            logger.warning(
                f"{self.classname}: The spacing is not a valid number, setting to None"
            )
            self.__spacing = None
        if self.__dims is not None and self.__spacing is not None:
            self.__center = np.array(self.__dims * self.spacing, dtype=np.float32) / 2
            self.__center_offset = self.__center - self.__spacing / 2
        if self.__dims is not None and self.__spacing is not None:
            self.__lengths = np.array(self.dims * self.__spacing, dtype=np.float32)

    @property
    def center(self):
        """
        Center of the grid, read-only property calculated by dims and spacing
        """
        return self.__center

    @property
    def lengths(self):
        """
        Lengths of the grid.
        """
        return self.__lengths

    @property
    def padding(self):
        """
        The padding of the box when query the atoms within the grid. The default padding is set to be the cutoff distance.
        """
        return self.__padding

    @padding.setter
    def padding(self, value):
        self.__padding = float(value)

    @property
    def frame_offset(self):
        """
        The offset of the frame to be used in each frame-slice. This property only applies for static features.
        """
        return self.__frame_offset

    @frame_offset.setter
    def frame_offset(self, value):
        self.__frame_offset = int(value)

    def hook(self, featurizer):
        """
        Hook the feature generator back to the feature convolutor and obtain necessary attributes from the featurizer
        including the trajectory, active frame, convolution kernel etc

        Parameters
        ----------
        featurizer : nearl.featurizer.Featurizer
          The featurizer object describing the feature generation process

        Notes
        -----
        If the following attributes are not set manually, hook function will try to inherit them from the featurizer object:
        sigma, cutoff, outfile, outkey, padding, byres
        """
        log(f"{self}: Hooking feature ({self.__str__()}) to the featurizer. ")
        if self.dims is None and featurizer.dims is not None:
            self.dims = featurizer.dims
        if self.spacing is None and featurizer.spacing is not None:
            self.spacing = featurizer.spacing
        # Update this upon adding more variables to the feature
        for key in constants.COMMON_FEATURE_PARMS:
            # If the variable is not manually set, try to inherit the attributes from the featurizer
            if (
                getattr(self, key, None) is None
                and key in featurizer.FEATURE_PARMS
                and featurizer.FEATURE_PARMS[key] is not None
            ):
                keyval = featurizer.FEATURE_PARMS[key]
                setattr(self, key, keyval)
                log(
                    f"{self}: Inheriting the parameter from the featurizer: {key} {keyval}"
                )
                self.PARAMSPACE[key] = keyval

        # Setting coupled parameters or defaults if not set manually
        if self.padding is None:
            logger.warning(f"{self}: The padding is not set, setting to cutoff")
            self.padding = self.cutoff

        if self.frame_offset is None:
            logger.info(f"{self}: Setting the frame offset to 0")
            self.frame_offset = 0

        if getattr(self, "hdf_compress_level", 0):
            self.hdf_dump_opts["compression_opts"] = self.hdf_compress_level
            self.hdf_dump_opts["compression"] = "gzip"
            self.PARAMSPACE["HDF_OPTS"] = {
                "compression_opts": self.hdf_compress_level,
                "compression": "gzip",
            }

    @annotate("cache.topology", category="cache")
    def cache(self, trajectory):
        """
        Cache the needed weights for each atom in the trajectory for further Feature.query() function

        Parameters
        ----------
        trajectory : nearl.io.traj.Trajectory
        """
        # The resids and atomic_numbers depend only on the topology, not on the
        # per-feature selection. Compute them once per topology and share the
        # result across all features to avoid re-iterating trajectory.top.atoms.
        top = trajectory.top
        scope = Feature._topology_cache.get(get_ident())
        cached = scope.get("columns") if scope is not None else None
        if (
            self.force_recache
            or cached is None
            or cached[0] is not top
            or len(cached[1]) != top.n_atoms
        ):
            native = None
            if (
                scope is not None
                and type(top) is pt.Topology
                and os.getenv("NEARL_NATIVE_CHEM") == "1"
            ):
                # Import the Python binding before loading the optional
                # bridge. Non-chemical channels must not require RDKit.
                try:
                    from openbabel import openbabel as ob

                    from .. import chem_actions
                except ImportError:
                    pass
                else:
                    if chem_actions.version == ob.OBReleaseVersion():
                        native = chem_actions
            if native is None:
                atoms = list(top.atoms)
                resids = np.array([i.resid for i in atoms], dtype=int)
                atomic_numbers = np.array([i.atomic_number for i in atoms], dtype=int)
            else:
                resids, atomic_numbers = native.columns(top)
            if scope is not None:
                scope["columns"] = (top, resids, atomic_numbers)
                scope["native"] = native
        else:
            _, resids, atomic_numbers = cached
        self.resids = resids
        self.atomic_numbers = atomic_numbers

        if self.selection is None:
            # If the selection is not set, select all the atoms
            self.selected = np.full(len(self.atomic_numbers), True, dtype=bool)
        elif isinstance(self.selection, str):
            # If the selection is a string, select the atoms based on the selection string
            selected = top.select(self.selection)
            self.selected = np.full(len(self.atomic_numbers), False, dtype=bool)
            self.selected[selected] = True
            log(
                f"{self}: Selected {np.count_nonzero(self.selected)} atoms based on the selection string"
            )
        elif isinstance(self.selection, (list, tuple, np.ndarray)):
            if len(self.selection) != len(self.atomic_numbers):
                logger.warning(
                    f"{self.classname}: The length of selection array does not match the number of atoms {trajectory.n_atoms} in the topology. "
                )
            selected = np.array(self.selection)
            self.selected = np.full(len(self.atomic_numbers), False, dtype=bool)
            self.selected[selected] = True
            log(
                f"{self}: Selected {np.count_nonzero(self.selected)} atoms based on the selection string"
            )

    @annotate("Feature.query", category="query")
    def query(self, topology, frame_coords, focal_point):
        """
        Base function to query the coordinates within the the bounding box near the focal point and translate the coordinates to the center of the box

        Parameters
        ----------
        topology : pytraj.Topology
          The topology object
        frame_coords : np.ndarray
          The coordinates of the atoms
        focal_point : np.ndarray
          The focal points parsed from the your registered points see the featurizer object

        Returns
        -------
        final_mask : np.ndarray
          The boolean mask of the atoms within the bounding box; shape=(n_atoms,)
        final_coords : np.ndarray
          The coordinates within the bounding box; shape=(queried_n_atoms, 3)

        Notes
        -----
        The frame coordinates are explicitly tranlated to match the focued part to the center of the box.
        """
        assert focal_point.shape.__len__() == 1, (
            f"The focal point should be a 1D array with length 3, rather than the given {focal_point.shape}"
        )

        if (len(self.resids) != topology.n_atoms) or self.force_recache:
            logger.info(f"{self}: Dealing with inhomogeneous topology")
            if len(frame_coords.shape) == 2:
                self.cache(pt.Trajectory(xyz=np.array([frame_coords]), top=topology))
            else:
                self.cache(pt.Trajectory(xyz=frame_coords, top=topology))

        if self.center is None or self.lengths is None or self.padding is None:
            logger.warning(
                f"{self} Skipping the coordinates cropping due to the missing center, lengths or padding information"
            )
            return np.full(topology.n_atoms, True, dtype=bool), frame_coords
        else:
            # Crop first (on the untranslated coordinates, via shifted bounds), then
            # only translate the atoms that survive the crop.
            offset = self.__center_offset - focal_point.astype(np.float32)
            mask = crop(frame_coords, self.lengths, self.padding, self.spacing, offset)

            if np.count_nonzero(mask) == 0:
                logger.warning(
                    f"{self}: Did not find atoms in the bounding box near the focal point {np.round(focal_point, 1)}"
                )

            # Get the boolean array of residues within the bounding box
            if self.byres:
                with nvtx_range("query.byres", category="query"):
                    res_inbox = np.unique(self.resids[mask])
                    final_mask = np.isin(self.resids, res_inbox)
            else:
                final_mask = mask
            # Apply the selected atoms
            if self.selection is not None:
                with nvtx_range("query.selection", category="query"):
                    final_mask = final_mask * self.selected
            with nvtx_range("query.gather", category="query"):
                final_coords = commands.host_actions.gather_translate(
                    frame_coords, final_mask, offset
                )
            logger.debug(
                f"Returned {np.count_nonzero(final_mask)}; Selected {np.count_nonzero(self.selected)}; Total {len(final_mask)}. "
            )
            return final_mask, final_coords

    @annotate("dispatch.grid", category="gpu")
    def _dispatch_grid(self, command, coords, weights, *parameters):
        """Queue into the shared context; retain the pinned result until collection."""
        dims = tuple(self.dims)
        # Kernels launch asynchronously; the busy-time window starts here.
        t_launch = time.perf_counter() if Feature.gpu_busy_capture else None
        pending = getattr(commands.all_actions, "_dispatch_" + command)(
            np.ascontiguousarray(coords, dtype=np.float32),
            np.ascontiguousarray(weights, dtype=np.float32),
            np.asarray(dims, dtype=np.int32),
            float(self.spacing),
            float(self.cutoff),
            *parameters,
        )

        def collect():
            with nvtx_range("collect.result", category="gpu"):
                result = pending.result()
            if Feature.gpu_busy_capture:
                # pending.result() syncs the stream; elapsed time is the busy window.
                Feature.gpu_busy_seconds += time.perf_counter() - t_launch
            result = result.reshape(dims)
            if command == "density_flow" and np.isnan(result).any():
                log.warning(
                    f"Found nan in the return: {np.count_nonzero(np.isnan(result))}"
                )
            return result

        return collect

    def _dispatch(self, coords, weights):
        if len(coords) == 0:
            return lambda: self.run(coords, weights)
        return self._dispatch_grid(
            "frame_voxelize", coords, weights, float(self.sigma), 0
        )

    def _measure(self, func, *args):
        """Run a synchronous CUDA command, accumulating the busy-time window."""
        if Feature.gpu_busy_capture:
            t = time.perf_counter()
            ret = func(*args)
            Feature.gpu_busy_seconds += time.perf_counter() - t
            return ret
        return func(*args)

    def run(self, coords, weights):
        """
        By default voxelize the coordinates and weights

        Parameters
        ----------
        coords : np.ndarray
          The coordinates of the atoms within the bounding box
        weights : np.ndarray
          The weights of the atoms within the bounding box

        Returns
        -------
        ret_arr : np.ndarray
          The result feature array

        """
        if len(coords) == 0:
            logger.warning(
                f"{self.classname}: The coordinates from query method are empty, returning an all-zero array"
            )
            return np.zeros(self.dims, dtype=np.float32)
        st = time.perf_counter()
        ret = self._measure(
            commands.frame_voxelize,
            coords,
            weights,
            self.dims,
            self.spacing,
            self.cutoff,
            self.sigma,
        )
        logger.debug(
            f"Timing_STAT: {time.perf_counter() - st:.6f} seconds for {coords.shape[0]} atoms"
        )
        return ret

    def dump(self, result):
        """
        Dump the result feature to an HDF5 file, Feature.outfile and Feature.outkey should be set in its child class (Either via __init__ or hook function)

        Parameters
        ----------
        results : np.array
          The result feature array
        """
        logger.debug(
            f"{self.classname}: Dumping the result to the HDF5 file {self.outfile} with the key {self.outkey}"
        )
        if (
            ("outfile" in dir(self))
            and ("outkey" in dir(self))
            and (len(self.outfile) > 0)
        ):
            if np.isnan(result).sum() > 0:
                logger.warning(
                    f"{self.classname}: Found {np.isnan(result).sum()} NaN values in the result array"
                )
                result = np.nan_to_num(result).astype(
                    result.dtype
                )  # Replace NaN with 0
            if self.outshape is not None:
                self._append_result(
                    result,
                    self.outshape,
                    chunks=True,
                    compression="gzip",
                    compression_opts=self.hdf_compress_level,
                )
            elif len(self.dims) == 3:
                opts = self.hdf_dump_opts if self.hdf_compress_level else {}
                self._append_result(
                    result, (None, *self.dims), chunks=(1, *self.dims), **opts
                )
        else:
            logger.warning(
                f"{self.classname}: The outfile and/or outkey are not set, the result is not dumped into file. "
            )

    @annotate("append_hdf_data", category="dump")
    def _append_result(self, result, maxshape, **opts):
        handle = self._hdf_handle()
        data = np.array([result], dtype=np.float32)
        # Re-resolve nested paths (a parent may be aliased) and variable rows.
        if (
            self.outshape is not None
            or not isinstance(self.outkey, str)
            or "/" in self.outkey.lstrip("/")
            or handle is not self._hdf
            or h5py.version.version_tuple[:2] < (3, 8)
        ):
            self._dataset = None
            utils._append_dataset(
                handle, self.outkey, data, np.float32, maxshape, None, **opts
            )
            return
        dataset = self._dataset
        # A link deleted through a root alias can leave dataset.name unchanged.
        # Compare object identity without constructing another Dataset wrapper.
        if dataset:
            try:
                current = h5py.h5o.open(handle.id, self.outkey.encode("utf-8"))
            except KeyError:
                dataset = None
            else:
                try:
                    if current != dataset.id:
                        dataset = None
                finally:
                    current.close()
        else:
            dataset = None
        # Grid rows overwrite whole chunks. Keep metadata open without
        # retaining an HDF5 raw chunk cache per channel (0 selects defaults).
        opts["rdcc_nbytes"] = 1
        self._dataset = utils._append_dataset(
            handle,
            self.outkey,
            data,
            np.float32,
            maxshape,
            dataset,
            **opts,
        )

    def _hdf_handle(self):
        """
        Return a persistent h5py.File handle for this feature's outfile, opening it
        lazily on first use. Reusing a single handle across dump() calls avoids the
        repeated open/close overhead of the HDF5 file.
        """
        if self._hdf is None:
            self._hdf = h5py.File(self.outfile, "a")
        return self._hdf

    def close(self):
        """
        Close the persistent HDF5 file handle (if any) held by this feature.
        """
        self._dataset = None
        if self._hdf is not None:
            self._hdf.close()
            self._hdf = None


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


class DynamicFeature(Feature):
    """
    Base class for the dynamic features.

    Parameters
    ----------
    weight_type : str, default="mass"
      The weight type for the dynamic feature. Check :func:`nearl.features.cache_properties` for the available weight types
    agg : str, default="mean"
      The aggregation function for the dynamic feature.

    Notes
    -----
    Visit this function :func:`nearl.features.cache_properties` to get the available properties for the dynamic features.

    After processing each frames, an aggregation function is applied to the [F,D,D,D] tensor to reduce the tensor to a [D,D,D] tensor.
    The following aggregation functions are supported:

    +------------------------+------------------+
    | Aggregation Type       | Aggregation Type |
    +========================+==================+
    | mean                   | 1                |
    +------------------------+------------------+
    | standard_deviation     | 2                |
    +------------------------+------------------+
    | median                 | 3                |
    +------------------------+------------------+
    | variance               | 4                |
    +------------------------+------------------+
    | max                    | 5                |
    +------------------------+------------------+
    | min                    | 6                |
    +------------------------+------------------+
    | information_entropy    | 7                |
    +------------------------+------------------+
    | drift                  | 8                |
    +------------------------+------------------+

    """

    def __init__(self, agg="mean", weight_type="mass", **kwargs):
        super().__init__(**kwargs)
        self._agg_type = agg
        self._weight_type = weight_type
        # Need to manually handle the kwargs for specific features instances
        self.feature_args = kwargs
        self.MAX_ALLOWED_ATOMS = 9999  # Maximum allowed atoms in the box
        self.DEFAULT_COORD = 99999.0

    def __str__(self):
        ret = f"{self.classname} <agg:{self._agg_type}|weight:{self._weight_type}|cutoff:{self.cutoff}>"
        # for key, value in self.feature_args.items():
        #   ret += f"|{key}:{value}"
        # ret += ">"
        return ret

    @property
    def agg(self):
        """
        Accepted aggregation functions for the dynamic feature:
        """
        if self._agg_type in SUPPORTED_AGGREGATION:
            return SUPPORTED_AGGREGATION[self._agg_type]
        else:
            raise ValueError(
                f"The aggregation type is not recognized {self._agg_type}; "
                f"Available types are {list(SUPPORTED_AGGREGATION.keys())}"
            )

    @agg.setter
    def agg(self, value):
        assert isinstance(value, str), "The aggregation type should be a string"
        self._agg_type = value

    @property
    def weight_type(self):
        """
        Check SUPPORTED_FEATURES for the available weight types.

        Notes
        -----
        Be cautious about the partial charge (which contains both positive and negative values). A lot of aggregation functions compute weighted average (e.g. weighted center).
        Make sure that the weight and aggregation function valid in physical sense.
        """
        if self._weight_type in SUPPORTED_FEATURES:
            return SUPPORTED_FEATURES[self._weight_type]
        else:
            raise ValueError(
                f"The weight type is not recognized {self._weight_type}; Available types are {SUPPORTED_FEATURES.keys()}"
            )

    @weight_type.setter
    def weight_type(self, value):
        assert isinstance(value, str), "The weight type should be a string"
        self._weight_type = value

    def cache(self, trajectory):
        """
        Take the required weight type (self.weight_type) and cache the weights for each atom in the trajectory
        """
        super().cache(trajectory)  # Obtain the atomic number and residue IDs
        # A cooperative mixin may edit the topology after Feature.cache.
        # Only built-in classes can safely reuse the earlier columns.
        if (
            type(self) not in _BUILTIN_CACHES
            or cache_properties is not _BUILTIN_CACHE_PROPERTIES
            or Feature.cache is not _BUILTIN_CACHES[Feature]
        ):
            self.cached_array = cache_properties(
                trajectory, self.weight_type, **self.feature_args
            )
            return
        self.cached_array = _property_weights(
            trajectory,
            self.weight_type,
            self.atomic_numbers,
            self.resids,
            None,
            self.feature_args,
        )

    @annotate("DynamicFeature.query", category="query")
    def query(self, topology, frame_coords, focal_point):
        """
        Query the coordinates and weights and feed for the following self.run function

        Notes
        -----

        - self.MAX_ALLOWED_ATOMS: Depends on the GPU cache size for each thread
        - self.DEFAULT_COORD: The coordinates for padding of atoms in the box across required frames. Also hard coded in GPU code.

        The return weight array should be flattened to a 1D array

        """
        assert len(frame_coords.shape) == 3, (
            f"{self.classname}::Warning: from feature ({self.__str__()}): The coordinates should follow the convention (frames, atoms, 3); "
        )
        assert focal_point.shape.__len__() == 1, (
            f"The focal point should be a 1D array with length 3, rather than the given {focal_point.shape}"
        )

        # Crop/translate/gather run once for the whole batch, not once per frame.
        if (len(self.resids) != topology.n_atoms) or self.force_recache:
            logger.info(f"{self}: Dealing with inhomogeneous topology")
            self.cache(pt.Trajectory(xyz=frame_coords, top=topology))

        n_frames, n_atoms = frame_coords.shape[0], frame_coords.shape[1]

        if self.center is None or self.lengths is None or self.padding is None:
            logger.warning(
                f"{self} Skipping the coordinates cropping due to the missing center, lengths or padding information"
            )
            mask = np.ones((n_frames, n_atoms), dtype=np.bool_)
            offset = np.zeros(3, dtype=np.float32)
        else:
            offset = self.center - self.spacing / 2 - focal_point.astype(np.float32)
            mask = crop(
                frame_coords.reshape(-1, 3),
                self.lengths,
                self.padding,
                self.spacing,
                offset,
            ).reshape(n_frames, n_atoms)

            if self.selection is not None:
                with nvtx_range("query.selection", category="query"):
                    mask = mask & self.selected

            if self.byres:
                with nvtx_range("query.byres", category="query"):
                    resids = self.resids
                    for f in range(n_frames):
                        res_inbox = np.unique(resids[mask[f]])
                        mask[f] = np.isin(resids, res_inbox)

        with nvtx_range("query.batched_gather", category="query"):
            coords, weights, raw_counts, max_atom_nr = (
                commands.host_actions.batched_gather(
                    frame_coords,
                    mask,
                    offset,
                    self.cached_array,
                    self.MAX_ALLOWED_ATOMS,
                    self.DEFAULT_COORD,
                )
            )

        self._warn_counts(raw_counts)
        ret_coord = np.ascontiguousarray(coords[:, :max_atom_nr], dtype=np.float32)
        ret_weight = np.ascontiguousarray(
            weights[:, :max_atom_nr].flatten(), dtype=np.float32
        )
        return ret_coord, ret_weight

    def _warn_counts(self, raw_counts):
        n_frames = len(raw_counts)
        if np.any(raw_counts > self.MAX_ALLOWED_ATOMS):
            logger.warning(
                f"{self.classname}: The maximum allowed atom slice is {self.MAX_ALLOWED_ATOMS} but the maximum atom number is {int(raw_counts.max())}"
            )
        zero_count = int(np.count_nonzero(raw_counts == 0))
        if zero_count > 0 and config.verbose():
            logger.warning(
                f"{self.classname}: {zero_count} out of {n_frames} frames has no atoms in the box. The coordinates will be padded with {self.DEFAULT_COORD} and 0.0 for the weights."
            )

    def run(self, frames, weights):
        """
        Run the dynamic feature algorithm
        """
        raise NotImplementedError(
            "The run function should be implemented in the child class"
        )


# Load concrete implementations after their common base classes. Keep the
# public imports and the hook identity tables in one place.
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
from .density import DensityFlow
from .labels import LabelAffinity, LabelIdentity, LabelPCDT, LabelRMSD
from .labels import LabelStepping as LabelStepping
from .observers import MarchingObservers

# Capture the original implementations before callers can patch these classes.
# _shared may be imported much later, after application setup.
_BUILTIN_QUERIES = {
    cls: cls.query for cls in (DynamicFeature, DensityFlow, MarchingObservers)
}
_BUILTIN_RUNS = {cls: cls.run for cls in _BUILTIN_QUERIES}
_BUILTIN_MEASURE = Feature._measure

_BUILTIN_CACHE_PROPERTIES = cache_properties
_BUILTIN_CACHES = {
    cls: cls.cache
    for cls in tuple(globals().values())
    if isinstance(cls, type) and issubclass(cls, Feature)
}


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
