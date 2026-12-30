"""Create eight ligand and pocket feature channels on a CUDA device."""

import os
from pathlib import Path
from tempfile import mkdtemp

import h5py
import numpy as np

import nearl
import nearl.features
import nearl.featurizer
import nearl.io

if __name__ == "__main__":
    EXAMPLE_DATA = nearl.get_example_data(
        os.getenv("NEARL_EXAMPLE_DIR", "nearl_examples")
    )

    # Initialize the trajectory loader
    loader = nearl.io.TrajectoryLoader(EXAMPLE_DATA["MINI_TRAJSET"], mask="!:T3P")
    print(f"{len(loader)} trajectories detected")

    # Initialize the featurizer
    outfile = Path(mkdtemp(prefix="nearl-quick-")) / "features.h5"
    FEATURIZER_PARMS = {
        "dimensions": 32,  # Dimension of the 3D grid
        "lengths": 16,  # Length of the 3D grid in Angstrom, it yields 0.5 resolution
        "time_window": 10,  # Number of frames to slice each trajectory
        "sigma": 1.5,
        "cutoff": 3.5,
        "outfile": str(outfile),
    }
    featurizer = nearl.featurizer.Featurizer(FEATURIZER_PARMS)

    # Use a simple list of features
    features_list = [
        nearl.features.Aromaticity(selection=":LIG", outkey="arom_lig"),
        nearl.features.Aromaticity(selection="!(:LIG,T3P)", outkey="arom_prot"),
    ]
    featurizer.register_features(features_list)

    # Register features individually
    featurizer.register_feature(
        nearl.features.Mass(selection=":LIG", outkey="lig_annotation")
    )
    featurizer.register_feature(
        nearl.features.Mass(selection="!(:LIG,T3P)", outkey="prot_annotation")
    )

    # Use a dictionary of features
    feature_dict = {}
    feature_dict["obs_density_lig"] = nearl.features.MarchingObservers(
        selection=":LIG",
        obs="density",
        agg="mean",
        weight_type="mass",
        outkey="obs_density_lig",
    )
    feature_dict["obs_density_prot"] = nearl.features.MarchingObservers(
        selection="!(:LIG,T3P)",
        obs="density",
        agg="mean",
        weight_type="mass",
        outkey="obs_density_prot",
    )
    feature_dict["df_mass_std_lig"] = nearl.features.DensityFlow(
        selection=":LIG",
        agg="standard_deviation",
        weight_type="mass",
        outkey="df_mass_std_lig",
    )
    feature_dict["df_mass_std_prot"] = nearl.features.DensityFlow(
        selection="!(:LIG,T3P)",
        agg="standard_deviation",
        weight_type="mass",
        outkey="df_mass_std_prot",
    )
    featurizer.register_features(feature_dict)

    # Register the trajectory loader, focused selection and start the main loop
    featurizer.register_trajloader(loader)
    featurizer.register_focus([":LIG"], "mask")
    featurizer.run()

    # Inspect the output
    print(outfile)
    with h5py.File(outfile, "r") as hdf:
        for key in sorted(set(hdf) - {"featurizer_parms"}):
            channel = hdf[key][:]
            print(key, channel.shape)
            assert channel.shape == (10, 32, 32, 32)
            assert np.isfinite(channel).all()
        assert not np.allclose(hdf["arom_lig"][:], hdf["arom_prot"][:])
