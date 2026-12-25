"""Trajectory and structure labels."""

import numpy as np
import pytraj as pt

from .. import config, log, utils
from .base import Feature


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
        # Keep the label dtype stable when an affinity crosses the clamp.
        return (min(final_label, type(final_label)(5)),)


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
