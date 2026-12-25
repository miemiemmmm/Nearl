"""Marching observer grids."""

import time

from .. import commands
from .._feature_types import SUPPORTED_OBSERVATION
from .base import DynamicFeature, logger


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
