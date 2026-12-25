"""Trajectory density grids."""

import time

from .. import commands
from .base import DynamicFeature, logger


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
