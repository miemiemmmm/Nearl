import logging
import os
import subprocess
import tempfile
import time
from contextlib import contextmanager
from threading import get_ident
from typing import ClassVar

import h5py
import numpy as np
import pytraj as pt

from . import (  # local modules   # local static methods/objects
    commands,
    config,
    constants,
    log,
    utils,
)
from ._feature_types import SUPPORTED_AGGREGATION, SUPPORTED_OBSERVATION
from .profiling import annotate, nvtx_range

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

                    from . import chem_actions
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


class AtomicNumber(Feature):
    """
    Annotate each atoms with their atomic number.
    """

    def query(self, topology, frame_coords, focal_point):
        """
        Query the atomic coordinates and the atomic numbers as weights within the bounding box

        Notes
        -----
        By default, a slice of frame coordinates is passed to the querier function (typically 3 dimension shaped by [frames_number, atom_number, 3])
        However, for static feature, only one frame is needed.
        Hence, the querier function by default uses the first frame, Set the frame_offset to change this behavior.

        The focused part of the coords needs to be translated to the center of the box before sending to the runner function.
        """
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        self.cached_array = np.array(self.atomic_numbers, dtype=np.float32)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class Mass(Feature):
    """
    Annotate each atoms with their atomic mass.
    """

    def cache(self, trajectory):
        super().cache(trajectory)
        self.cached_array = np.array(
            [constants.ATOMICMASS[i] for i in self.atomic_numbers], dtype=np.float32
        )

    def query(self, topology, frame_coords, focal_point):
        """
        Get the atoms and weights within the bounding box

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
        coord_inbox : np.ndarray
          The coordinates of the atoms within the bounding box
        weights : np.ndarray
          The weights of the atoms within the bounding box

        Notes
        -----
        If a multiple frames are put to static feature, the frame_coords will take the first frame.

        Run the query method from the parent class to get the mask of the atoms within the bounding box.

        Before sending the coordinates to the runner function, move the coordinates to the center of the box.
        """
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]

        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class HeavyAtom(Feature):
    """
    Annotate each atoms as heavy atom or not (heavy atoms are encoded 1, otherwise 0).

    Parameters
    ----------
    default_weight : int, default 1
      The default weight of the heavy atoms.
    """

    def __init__(self, default_weight=1, **kwargs):
        super().__init__(**kwargs)
        self.default_weight = default_weight

    def cache(self, trajectory):
        """
        Prepare the heavy atom weights
        """
        super().cache(trajectory)
        self.cached_array = np.full(len(self.resids), 0, dtype=np.float32)
        self.cached_array[np.where(self.atomic_numbers > 1)] = self.default_weight

    def query(self, topology, frame_coords, focal_point):
        """
        Get the atoms and weights within the bounding box
        """
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class Radius(Feature):
    def cache(self, trajectory):
        super().cache(trajectory)
        self.cached_array = np.array(
            [constants.ATOMICRADIUS[i] for i in self.atomic_numbers], dtype=np.float32
        )

    def query(self, topology, frame_coords, focal_point):
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class Aromaticity(Feature):
    """
    Annotate each atoms as aromatic atom or not (aromatic atoms are encoded 1, otherwise 0).

    Parameters
    ----------
    reverse : bool, default False
      Set to True if you want to get the non-aromatic atoms to be 1; The aromaticity is calculated by OpenBabel.
    """

    def __init__(self, reverse=None, **kwargs):
        super().__init__(**kwargs)
        self.reverse = reverse

    def cache(self, trajectory):
        super().cache(trajectory)
        from . import chemtools

        atoms_aromatic = chemtools.label_aromaticity(trajectory)

        if self.reverse:
            self.cached_array = np.array(
                [1 if i == 0 else 0 for i in atoms_aromatic], dtype=np.float32
            )
        else:
            self.cached_array = np.array(atoms_aromatic, dtype=np.float32)

    def query(self, topology, frame_coords, focal_point):
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class Ring(Feature):
    """
    Annotate each atoms as ring atom or not (ring atoms are encoded 1, otherwise 0).

    Parameters
    ----------
    reverse : bool, default False
      Set to True if you want to get the non-ring atoms to be 1; The ring status is calculated by OpenBabel.
    """

    def __init__(self, reverse=False, **kwargs):
        super().__init__(**kwargs)
        # Set reverse to True if you want to get the non-ring atoms to be 1
        self.reverse = reverse

    def cache(self, trajectory):
        super().cache(trajectory)
        from . import chemtools

        atoms_in_ring = chemtools.label_ring_status(trajectory)

        if self.reverse:
            self.cached_array = np.array(
                [1 if i == 0 else 0 for i in atoms_in_ring], dtype=np.float32
            )
        else:
            self.cached_array = np.array(atoms_in_ring, dtype=np.float32)

    def query(self, topology, frame_coords, focal_point):
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class Selection(Feature):
    """
    Annotate each atoms with the selection of the user (selected atoms are encoded 1, otherwise 0).

    Parameters
    ----------
    default_value : int, default 1
      The default value of the weights for the selected atoms.

    Notes
    -----
    The argument `selection` is required to be set in the constructor.
    """

    def __init__(self, default_value=1, **kwargs):
        if "selection" not in kwargs:
            raise ValueError(f"{self.classname}: The selection parameter should be set")
        super().__init__(**kwargs)
        self.default_value = default_value

    def cache(self, trajectory):
        super().cache(trajectory)
        self.cached_array = np.full(trajectory.top.n_atoms, 0, dtype=np.float32)
        self.cached_array[self.selected] = self.default_value

    def query(self, topology, frame_coords, focal_point):
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        assert len(weights) == len(coord_inbox), (
            f"{self.classname}: The length of weights {len(weights)} does not match the length of coordinates {len(coord_inbox)}"
        )
        return coord_inbox, weights


class HBondDonor(Feature):
    """
    Annotate each atoms with the hydrogen bond donor atoms (donor atoms are encoded 1, otherwise 0).
    """

    def cache(self, trajectory):
        super().cache(trajectory)
        from . import chemtools

        atoms_hbond_donor = chemtools.label_hbond_donor(trajectory)

        self.cached_array = np.array(atoms_hbond_donor, dtype=np.float32)

    def query(self, topology, frame_coords, focal_point):
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class HBondAcceptor(Feature):
    """
    Annotate each atoms with the hydrogen bond acceptor atoms (acceptor atoms are encoded 1, otherwise 0).
    """

    def cache(self, trajectory):
        super().cache(trajectory)
        from . import chemtools

        atoms_hbond_acceptor = chemtools.label_hbond_acceptor(trajectory)

        self.cached_array = np.array(atoms_hbond_acceptor, dtype=np.float32)

    def query(self, topology, frame_coords, focal_point):
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class Hybridization(Feature):
    """
    Annotate each atoms with the hybridization of the atoms (integer range from 0 to 3).
    """

    def cache(self, trajectory):
        super().cache(trajectory)
        from . import chemtools

        atoms_hybridization = chemtools.label_hybridization(trajectory)

        self.cached_array = np.asarray(atoms_hybridization, dtype=np.float32)

    def query(self, topology, frame_coords, focal_point):
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class Backbone(Feature):
    """
    Annotate each atoms with the backbone atoms (backbone atoms are encoded 1, otherwise 0).

    Parameters
    ----------
    reverse : bool, default False
      Set to True if you want to get the non-backbone atoms (sidechain) to be 1

    Notes
    -----
    Backbone atoms are defined as the atoms with the name "C", "O", "CA", "HA", "N" and "HN".
    The reverse parameter can be set to True to get the non-backbone atoms (sidechain) to be 1.
    """

    def __init__(self, reverse=False, **kwargs):
        super().__init__(**kwargs)
        self.reverse = reverse

    def cache(self, trajectory):
        super().cache(trajectory)
        backboneness = [
            1 if i.name in ["C", "O", "CA", "HA", "N", "HN"] else 0
            for i in trajectory.top.atoms
        ]
        if self.reverse:
            self.cached_array = np.array(
                [1 if i == 0 else 0 for i in backboneness], dtype=np.float32
            )
        else:
            self.cached_array = np.array(backboneness, dtype=np.float32)

    def query(self, topology, frame_coords, focal_point):
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class AtomType(Feature):
    """
    Annotate each atoms as the selected atom type (focus_element) or not (selected atoms are encoded 1, otherwise 0).

    Parameters
    ----------
    focus_element : int
      The atomic number of the atom type to be selected.
    """

    def __init__(self, focus_element, **kwargs):
        super().__init__(**kwargs)
        self.focus_element = int(focus_element)

    def __str__(self):
        ret_str = (
            f"{self.classname} <focus:{constants.ATOMICNR2SYMBOL[self.focus_element]}>"
        )
        return ret_str

    def cache(self, trajectory):
        super().cache(trajectory)
        self.cached_array = np.full(trajectory.top.n_atoms, 0, dtype=np.float32)
        self.cached_array[np.where(self.atomic_numbers == self.focus_element)] = 1

    def query(self, topology, frame_coords, focal_point):
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]

        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class PartialCharge(Feature):
    """
    Annotate each atom with their partial charge. The charges could be derived from multiple sources, including its own topology, manually set, external functions, or recomputed using ChargeFW2.

    Parameters
    ----------
    charge_type : str, "topology" by default
      The supported charge types can be "topology", "manual", "chargefw" and "external".
    charge_parm : str
      The charge parameter.
      If "topology", Nearl will refer to the charge values in the topology and this parameter will be ignored.
      In case of "manual", the charge_parm should be a dictionary with its trajectory identity as the key and the charge values as the value.
      The "external" type allows the user to pass the reference to an external function to calculate the charge values.
      In case of "chargefw", the charge_parm is the name of the charge method to be used in `ChargeFW2 <https://github.com/sb-ncbr/ChargeFW2>`_. Note that the computation of charge could be very expensive depending on the size of the structure. For more information about the charge types and parameters, please refer to its documentation.
    """

    def __init__(
        self, charge_type="topology", charge_parm=None, keep_sign="both", **kwargs
    ):
        super().__init__(**kwargs)
        self.charge_type = charge_type
        self.charge_parm = charge_parm
        if charge_type not in ["topology", "manual", "chargefw", "external"]:
            raise ValueError(
                f"{self.classname}: The charge type should be either 'topology', 'manual', 'chargefw' or 'external' rather than {charge_type}"
            )
        if keep_sign not in ["positive", "negative", "both", "p", "n", "b"]:
            raise ValueError(
                f"{self.classname}: The keep_sign parameter should be either positive/p, negative/n or both/b rather than {keep_sign}"
            )

        if keep_sign in ["positive", "p"]:
            self.keep_sign = "positive"
        elif keep_sign in ["negative", "n"]:
            self.keep_sign = "negative"
        elif keep_sign in ["both", "b"]:
            self.keep_sign = "both"

    def __str__(self):
        ret_str = f"{self.classname} <type:{self.charge_type}|sign:{self.keep_sign}>"
        return ret_str

    def cache(self, trajectory):
        super().cache(trajectory)
        if self.charge_type == "topology":
            if np.allclose(trajectory.top.charge, 0):
                raise ValueError(
                    f"{self.classname}: The charge values in the topology are all zero meaning the topology of the trajectory does not contain necessary charge information. "
                )
            else:
                self.cached_array = trajectory.top.charge

        elif self.charge_type == "manual":
            # If the charge type is manual, the charge values should be set manually
            assert len(self.charge_parm) == trajectory.top.n_atoms, (
                "The number of charge values does not match the number of atoms in the trajectory"
            )
            self.cached_array = self.charge_parm[trajectory.identity]
            self.cached_array = np.array(self.cached_array, dtype=np.float32)

        elif self.charge_type == "external":
            # Use external function to calculate the charge values
            self.cached_array = self.charge_parm(trajectory)

        elif self.charge_type == "chargefw":
            # Otherwise, compute the charges using the ChargeFW2
            # The following types are supported by ChargeFW:
            # "sqeqp",  "eem",  "abeem",  "sfkeem",  "qeq", "smpqeq",  "eqeq",  "eqeqc",  "delre",  "peoe",
            # "mpeoe",  "gdac",  "sqe",  "sqeq0",  "mgc", "kcm",  "denr",  "tsef",  "charge2",  "veem", "formal",
            try:
                import chargefw2_python as cfw
            except ImportError as e:
                raise ImportError(
                    f"{self.classname}: The ChargeFW2 is not installed. Check the https://github.com/sb-ncbr/ChargeFW2 for more information. "
                ) from e
            charges = None
            charge_values = None
            mol = None
            with tempfile.NamedTemporaryFile(suffix=".pdb") as f:
                pt.write_traj(
                    f.name, trajectory, format="pdb", frame_indices=[0], overwrite=True
                )
                filename = os.path.basename(f.name).split(".")[0]

                # Step 1: Load the molecule
                try:
                    mol = cfw.Molecules(f.name)
                except Exception as e:
                    logger.warning(
                        f"{self.classname}: Failed to load the molecule because of the following error:\n{e}"
                    )

                # Step 2: Calculate the charges
                try:
                    charges = cfw.calculate_charges(
                        mol, self.charge_type, self.charge_parm
                    )
                    if filename not in charges:
                        raise ValueError(
                            f"{self.classname}: The charges are not calculated for the file {filename}"
                        )
                    else:
                        charge_values = np.array(charges[filename], dtype=np.float32)
                        if len(charge_values) != trajectory.n_atoms:
                            raise ValueError(
                                f"{self.classname}: The number of charge values does not match the number of atoms in the trajectory"
                            )
                        else:
                            self.cached_array = charge_values
                except Exception as e:
                    # Step 3 (optional): If the default charge method fails, try alternative methods
                    subprocess.call(["cp", f.name, "/tmp/chargefailed.pdb"])
                    logger.warning(
                        f"{self.classname}: Default charge method {self.charge_type} failed due to the following error:\n{e}"
                    )
                    for method, parmfile in cfw.get_suitable_methods(mol):
                        if method == "formal":
                            continue
                        if len(parmfile) == 0:
                            parmfile = ""
                        else:
                            parmfile = parmfile[0].split(".")[0]
                        if len(parmfile) > 0:
                            log(
                                f"{self.classname}: Trying alternative charge methods {method} with {parmfile} parameter"
                            )
                        else:
                            log(
                                f"{self.classname}: Trying alternative charge methods {method} without parameter file"
                            )
                        try:
                            charges = cfw.calculate_charges(mol, method, parmfile)
                            if filename not in charges:
                                continue
                            else:
                                charge_values = np.array(
                                    charges[filename], dtype=np.float32
                                )
                                if len(charge_values) != trajectory.n_atoms:
                                    continue
                                else:
                                    log(
                                        f"{self.classname}: Finished the charge computation with {method} method"
                                        + (
                                            " without parameter file"
                                            if len(parmfile) == 0
                                            else " with parameter file"
                                        )
                                    )
                                    self.cached_array = charge_values
                                    break
                        except Exception as e:
                            logger.warning(
                                f"{self.classname}: Failed to calculate molecular charge (Alternative charge types) because of the following error:\n {e}"
                            )
                            continue

            if charges is None or charge_values is None:
                raise RuntimeError(
                    f"{self.classname}: The charge computation failed for all attempted ChargeFW2 methods."
                )

        assert self.cached_array is not None, (
            f"{self.classname}: The charge values are not set. Please check the charge type and parameters. "
        )
        assert len(self.cached_array) == trajectory.n_atoms, (
            f"{self.classname}: The number of charge values does not match the number of atoms in the trajectory. "
        )

        # Final check of the needed sign of the charge values
        if self.keep_sign in ["positive", "p"]:
            self.cached_array = np.maximum(self.cached_array, 0)
        elif self.keep_sign in ["negative", "n"]:
            self.cached_array = np.minimum(self.cached_array, 0)

    def query(self, topology, frame_coords, focal_point):
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class Electronegativity(Feature):
    """
    Annotate each atoms with the electronegativity of the atoms. The electronegativity is from the https://periodictable.com/.
    """

    def cache(self, trajectory):
        super().cache(trajectory)
        self.cached_array = np.array(
            [constants.ELECNEG[i] for i in self.atomic_numbers], dtype=np.float32
        )

    def query(self, topology, frame_coords, focal_point):
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


class Hydrophobicity(Feature):
    """
    Annotate each atoms with the hydrophobicity of the atoms.

    Notes
    -----
    The hydrophobicity is calculated by the absolute difference between the electronegativity of the atom and the electronegativity of the carbon atom.
    """

    def cache(self, trajectory):
        super().cache(trajectory)
        elecnegs = np.array(
            [constants.ELECNEG[i] for i in self.atomic_numbers], dtype=np.float32
        )
        self.cached_array = np.abs(elecnegs - constants.ELECNEG[6])

    def query(self, topology, frame_coords, focal_point):
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights


###############################################################################
# Label-Tyep Features
###############################################################################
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


class DensityFlow(DynamicFeature):
    """
    Perform Density flow algorithm on the registered trajectories. Each frame is firstly voxelized into 3D grid (sized [F,D,D,D]), and then aggregated the time dimension to a 3D grid (sized [D,D,D]).

    Notes
    -----
    .. note::

      For weight types, please refer to the :func:`nearl.features.cache_properties` function.

      For aggregation types, please refer to the :class:`nearl.features.DynamicFeature` .

    """

    def __str__(self):
        ret = f"{self.classname} <agg:{self._agg_type}|weight:{self._weight_type}|cutoff:{self.cutoff}|sigma:{self.sigma}>"
        return ret

    def query(self, topology, frame_coords, focal_point):
        ret_coord, ret_weight = super().query(topology, frame_coords, focal_point)
        return ret_coord, ret_weight

    def _dispatch(self, frames, weights):
        return self._dispatch_grid(
            "density_flow", frames, weights, float(self.sigma), int(self.agg)
        )

    def run(self, frames, weights):
        """
        Take frames of coordinates and weights to run the density flow algorithm.

        Parameters
        ----------
        frames : np.array
          The coordinates of the atoms in the frames.
        weights : np.array
          The weights of the atoms in the frames. NOTE: The weight has to match the number of atoms in the frames.

        Returns
        -------
        ret_arr : np.array
          The dynamic feature array with the dimensions of self.dims

        """
        st = time.perf_counter()
        ret_arr = self._measure(
            commands.density_flow,
            frames,
            weights,
            self.dims,
            self.spacing,
            self.cutoff,
            self.sigma,
            self.agg,
        )
        logger.debug(
            f"Timing_PDF: {time.perf_counter() - st:.6f} seconds for {frames.shape[1]} atoms"
        )

        return ret_arr.reshape(self.dims)


class MarchingObservers(DynamicFeature):
    """
    Perform the marching observers algorithm on the registered trajectories. Each 3D voxel serves as a observer and the algorithm marches through the voxels to observe the motion of the atoms in the trajectory (sized [F,D,D,D]). The marching observers algorithm is then aggregated to a 3D grid (sized [D,D,D]).

    Notes
    -----
    Direct Count-based Observables

    +------------------------+------------------+
    | Property Name          | Property Type    |
    +========================+==================+
    | existence              | 1                |
    +------------------------+------------------+
    | direct_count           | 2                |
    +------------------------+------------------+
    | distinct_count         | 3                |
    +------------------------+------------------+

    Weight-based Observables

    +------------------------+------------------+
    | Property Name          | Property Type    |
    +========================+==================+
    | mean_distance          | 11               |
    +------------------------+------------------+
    | cumulative_weight      | 12               |
    +------------------------+------------------+
    | density                | 13               |
    +------------------------+------------------+
    | dispersion             | 14               |
    +------------------------+------------------+
    | eccentricity           | 15               |
    +------------------------+------------------+
    | radius_of_gyration     | 16               |
    +------------------------+------------------+

    For weight types, please refer to the :func:`nearl.features.cache_properties` function.

    For aggregation types, please refer to the :class:`nearl.features.DynamicFeature` .

    """

    def __init__(self, obs="existence", **kwargs):
        # Just omit the sigma parameter while the inheritance.
        # while initialization of the parent class, weight_type, cutoff, agg are set
        super().__init__(**kwargs)
        self._obs_type = obs  # Directly pass to the CUDA voxelizer

    def __str__(self):
        return f"{self.classname} <obs:{self._obs_type}|type:{self._weight_type}|agg:{self._agg_type}|cutoff:{self.cutoff}>"

    @property
    def obs(self):
        """
        The observation type for the marching observers algorithm
        """
        if self._obs_type in SUPPORTED_OBSERVATION:
            return SUPPORTED_OBSERVATION[self._obs_type]
        else:
            raise ValueError(
                f"The observation type is not recognized {self._obs_type}; Available types are {SUPPORTED_OBSERVATION.keys()}"
            )

    @obs.setter
    def obs(self, value):
        assert isinstance(value, str), "The observation type should be a string"
        self._obs_type = value

    def query(self, topology, coordinates, focus):
        """
        Query the coordinates and weights from a set of frames and return the feature array

        Notes
        -----
        Use the same method to query the coordinates and weights as the parent class

        """
        ret_coord, ret_weight = super().query(topology, coordinates, focus)
        return ret_coord, ret_weight

    def _dispatch(self, coords, weights):
        return self._dispatch_grid(
            "marching_observer", coords, weights, self.obs, self.agg
        )

    def run(self, coords, weights):
        """
        Get several frames and perform the marching observers algorithm

        Parameters
        ----------
        coords : np.array
          The coordinates of the atoms in the frames.
        weights : np.array
          The weights of the atoms in the frames.

        Returns
        -------
        ret_arr : np.array
          The feature array with the dimensions of self.dims
        """
        st = time.perf_counter()
        ret_arr = self._measure(
            commands.marching_observer,
            coords,
            weights,
            self.dims,
            self.spacing,
            self.cutoff,
            self.obs,
            self.agg,
        )
        logger.debug(
            f"Timing_OBS: {time.perf_counter() - st:.6f} seconds for {coords.shape[1]} atoms"
        )
        return ret_arr.reshape(self.dims)


# Capture the original implementations before callers can patch these classes.
# _shared may be imported much later, after application setup.
_BUILTIN_QUERIES = {
    cls: cls.query for cls in (DynamicFeature, DensityFlow, MarchingObservers)
}
_BUILTIN_RUNS = {cls: cls.run for cls in _BUILTIN_QUERIES}
_BUILTIN_MEASURE = Feature._measure


###############################################################################
# Label-Tyep Features
###############################################################################
class LabelIdentity(Feature):
    """
    Return the identity attribute of the trajectory as meta-data.

    Notes
    -----
    In default Trajectory type, the identity is the file name

    In MisatoTraj Trajectory type, the identity is the PDB code

    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def cache(self, trajectory):
        """
        Cache the trajectory identity for the feature query.

        """
        super().cache(trajectory)
        self.identity = trajectory.identity

    def query(self, *args):
        """
        Return the identity of the trajectory and there is no dependency on the frame slices.

        """
        return self.identity


class LabelAffinity(Feature):
    """
    Read the PDBBind table and return the affinity values according to the pdbcode (identity from the trajectory)

    Parameters
    ----------
    baseline_map : str
      The path to the baseline map for the affinity values
    **kwargs : dict
      The additional arguments for the parent class :class:`nearl.features.Feature`

    Attributes
    ----------
    baseline_table : pd.DataFrame
      The baseline table for the affinity values.
    base_value : float
      The base value for the affinity values, searched in the :func:`cache <nearl.features.LabelAffinity.cache>` and
      :func:`search_baseline <nearl.features.LabelAffinity.search_baseline>` functions.

    """

    def __init__(self, baseline_map, colname="pK", **kwargs):
        super().__init__(outshape=(None,), **kwargs)
        try:
            import pandas as pd
        except ImportError as e:
            raise ImportError(
                "The pandas module is required for the LabelAffinity feature"
            ) from e
        self.baseline_table = pd.read_csv(baseline_map, header=0, delimiter=",")
        self.base_value = None
        self.colname = colname
        if self.colname not in self.baseline_table.columns:
            raise ValueError(
                f"The column name {self.colname} is not found in the baseline table"
            )

    def search_baseline(self, pdbcode):
        """
        Search the baseline value based on the PDB code.

        Notes
        -----
        The default implementation here is to read the csv from PDBBind dataset and search through the PDB code.
        Override this function to customize the search method for baseline affinity.

        We recommend to use a map from the trajectory identity to the affinity values.

        """
        pdbcode = utils.get_pdbcode(pdbcode)  # This returns the pdbcode in lower case
        if pdbcode in self.baseline_table["pdbcode"].values:
            row = self.baseline_table.loc[self.baseline_table["pdbcode"] == pdbcode]
            return row[self.colname].values[0]
        else:
            raise ValueError(f"Cannot find the baseline value for {pdbcode}")

    def cache(self, trajectory):
        """
        Loop up the baseline values from the designated table and cache the pairwise closest distances.

        Notes
        -----
        In this base type, it does not
        the super.cache() is not needed.

        """
        # IMPORTANT: Retrieve the base value based on the trajectory identity
        self.base_value = self.search_baseline(trajectory.identity)
        if config.verbose():
            log(
                f"{self.classname}: Affinity value of {trajectory.identity} is {self.base_value}"
            )

    def query(self, *args):
        """
        Return the for the baseline affinity based on the :func:`nearl.io.traj.Trajectory.identity`. No extra trajectory information is needed.
        """
        return (self.base_value,)

    def run(self, affinity_val):
        if config.verbose() or config.debug():
            log(f"{self.classname}: The affinity value is {affinity_val:4.2f}")
        return affinity_val


class LabelStepping(LabelAffinity):
    """
    Convert the base class affinity value to a steping function. Could convert the regression problem to a classification problem.
    """

    def query(self, *args):
        assert self.base_value is not None, (
            "The base value should be set before the query"
        )
        final_label = self.base_value // 2
        final_label = min(final_label, 5)
        return (final_label,)


class LabelRMSD(LabelAffinity):
    def __init__(self, base_value=0, outshape=(None,), **kwargs):
        if "selection" not in kwargs:
            raise ValueError("The selection should be set for the RMSD label feature")
        super().__init__(outshape=outshape, **kwargs)
        self.base_value = float(base_value)

    def cache(self, trajectory):
        # Cache the address of the trajectory for further query of the RMSD array based on focused points
        super().cache(trajectory)
        RMSD_CUTOFF = 8
        self.refframe = trajectory[0]
        self.cached_array = pt.rmsd_nofit(
            trajectory, mask=self.selection, ref=self.refframe
        )
        self.cached_array = np.minimum(
            self.cached_array, RMSD_CUTOFF
        )  # Set a cutoff RMSD for limiting the z-score

    def query(self, topology, frames, focus):
        # Query points near the area around the focused point
        # Major problem, How to use the cached array to query the label based on the focused point
        # Only need the topology and the frames.
        tmptraj = pt.Trajectory(xyz=frames, top=topology)
        rmsd_arr = pt.rmsd_nofit(tmptraj, mask=self.selection, ref=self.refframe)
        # refcoord = self.refframe.xyz[self.selected]
        rmsd = np.mean(rmsd_arr)
        result = self.base_value * (1 - 0.1 * (rmsd / 8.0))
        return (result,)


class LabelPCDT(LabelAffinity):
    """
    Label the feature based on the cosine similarity between the PCDT of the focused point and the cached PCDT array.

    Parameters
    ----------
    selection : str or list, tuple, np.ndarray
      The selection of the atoms for the PCDT calculation
    search_cutoff : float, default=None
      The cutoff distance for limiting the outliers in the PCDT calculation
    **kwargs : dict
      The additional arguments for the parent class :class:`nearl.features.LabelAffinity`

    """

    def __init__(self, selection=None, search_cutoff=None, **kwargs):
        # Initialize the self.base_value in the parent class
        super().__init__(**kwargs)
        # Pairs of atoms for the PCDT calculation
        self.selection_prototype = selection
        self.selected = None
        self.selected_counterpart = None

        self.refframe = None
        self.cached_array = None
        self.search_cutoff = search_cutoff

    def cache(self, trajectory):
        """
        Cache the Pairwise Closest DisTance (PCDT) array for the conformation-based penalty calculation
        """
        # IMPORTANT: Retrieve the base value based on the trajectory identity (self.base_value) in the parent class
        super().cache(trajectory)

        # Parse the selection and the counterpart selection
        if isinstance(self.selection_prototype, str):
            selected = trajectory.top.select(self.selection_prototype)
        elif isinstance(self.selection_prototype, (list, tuple, np.ndarray)):
            selected = np.array([int(i) for i in self.selection_prototype])
        else:
            raise TypeError(
                "The selection should be either a string or a list of atom indices"
            )

        # IMPORTANT: Set the global reference frame for the trajectory
        # This allows a fixed pair of atoms for the PCDT calculation
        self.refframe = trajectory[0]
        self.selected = selected
        self.selected_counterpart = np.full(len(selected), 0, dtype=int)
        backbone_cb = trajectory.top.select("@C, @N, @CA, @O, @CB")
        for i in range(len(selected)):
            dist = np.linalg.norm(
                self.refframe.xyz[selected[i]] - self.refframe.xyz[backbone_cb], axis=1
            )
            self.selected_counterpart[i] = backbone_cb[np.argmin(dist)]

        self.cached_array = utils.compute_pcdt(
            trajectory,
            self.selected,
            self.selected_counterpart,
            ref=self.refframe,
            return_info=False,
        )

        # Set a cutoff distance for limiting outliers in the PCDT
        if self.search_cutoff is not None:
            self.cached_array = np.minimum(self.cached_array, self.search_cutoff)

    def query(self, topology, frames, focus):
        """
        Compute the PCDT of the frame slice and return the final value based on the cached PCDT array

        Notes
        -----
        This function applies a Z-score-based penalty to the original base pK value.

        """
        tmptraj = pt.Trajectory(xyz=frames, top=topology)
        pdist_arr = utils.compute_pcdt(
            tmptraj,
            self.selected,
            self.selected_counterpart,
            ref=self.refframe,
            return_info=False,
        )
        if self.search_cutoff is not None:
            pdist_arr = np.minimum(pdist_arr, self.search_cutoff)

        # Per atom Z-score calculation
        mean_0 = np.mean(self.cached_array, axis=1)
        mean_1 = np.mean(pdist_arr, axis=1)
        std_0 = np.std(self.cached_array, axis=1)

        # Avoid the potential division by zero
        if np.any(std_0 == 0):
            # log(f"DEBUG: The standard deviation of the cached PCDT array is zero for some atoms")
            if self.search_cutoff is not None:
                std_0[std_0 == 0] = self.search_cutoff
            else:
                std_0[std_0 == 0] = 6.0

        # Z-score makes the feature too noisy
        z_scores = (mean_0 - mean_1) / std_0
        z_score = np.mean(z_scores)
        penalty = abs(np.mean(z_score))
        # try with cosine similarity
        # penalty = 1 - max(np.dot(mean_0, mean_1) / ((np.linalg.norm(mean_0) * np.linalg.norm(mean_1))), 0)
        # result = penalty
        # print("====>>>>", penalty)
        result = self.base_value * (1 - 0.1 * penalty)

        return (result,)


# Capture the original methods here, before applications can override a cache
# and then import the producer. Some dynamic properties also call static caches.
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
