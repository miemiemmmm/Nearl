"""Per-atom descriptors and static grid features."""

import os
import subprocess
import tempfile

import numpy as np
import pytraj as pt

from .. import constants, log
from .base import Feature, logger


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
        For a window, select ``frame_offset`` (the first frame by default).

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
        """Return local coordinates and aligned atomic radii for the selected frame."""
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
        from .. import chemtools

        atoms_aromatic = chemtools.label_aromaticity(trajectory)

        if self.reverse:
            self.cached_array = np.array(
                [1 if i == 0 else 0 for i in atoms_aromatic], dtype=np.float32
            )
        else:
            self.cached_array = np.array(atoms_aromatic, dtype=np.float32)

    def query(self, topology, frame_coords, focal_point):
        """Return local coordinates and aligned aromaticity flags for the selected frame."""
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
        from .. import chemtools

        atoms_in_ring = chemtools.label_ring_status(trajectory)

        if self.reverse:
            self.cached_array = np.array(
                [1 if i == 0 else 0 for i in atoms_in_ring], dtype=np.float32
            )
        else:
            self.cached_array = np.array(atoms_in_ring, dtype=np.float32)

    def query(self, topology, frame_coords, focal_point):
        """Return local coordinates and aligned ring flags for the selected frame."""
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
        """Return local coordinates and aligned selection weights for the selected frame."""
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
        from .. import chemtools

        atoms_hbond_donor = chemtools.label_hbond_donor(trajectory)

        self.cached_array = np.array(atoms_hbond_donor, dtype=np.float32)

    def query(self, topology, frame_coords, focal_point):
        """Return local coordinates and aligned donor flags for the selected frame."""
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
        from .. import chemtools

        atoms_hbond_acceptor = chemtools.label_hbond_acceptor(trajectory)

        self.cached_array = np.array(atoms_hbond_acceptor, dtype=np.float32)

    def query(self, topology, frame_coords, focal_point):
        """Return local coordinates and aligned acceptor flags for the selected frame."""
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
        from .. import chemtools

        atoms_hybridization = chemtools.label_hybridization(trajectory)

        self.cached_array = np.asarray(atoms_hybridization, dtype=np.float32)

    def query(self, topology, frame_coords, focal_point):
        """Return local coordinates and aligned hybridization weights for the selected frame."""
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
        """Return local coordinates and aligned backbone flags for the selected frame."""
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
        """Return local coordinates and aligned atom type weights for the selected frame."""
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
        """Return local coordinates and aligned partial charges for the selected frame."""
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
        """Return local coordinates and aligned electronegativities for the selected frame."""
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
        """Return local coordinates and aligned hydrophobicity weights for the selected frame."""
        if frame_coords.shape.__len__() == 3:
            frame_coords = frame_coords[self.frame_offset]
        idx_inbox, coord_inbox = super().query(topology, frame_coords, focal_point)
        weights = self.cached_array[idx_inbox]
        return coord_inbox, weights
