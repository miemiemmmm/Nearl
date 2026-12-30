Map each trajectory to a custom site
====================================

A site defined by atom indices can silently move when a different topology
reorders the atoms. The ``json`` mode lets you compute a separate group of
indices for each trajectory before featurization. It produces one center per
complete time window, using the first frame as in :doc:`tutorial3`.

Build an index map
------------------

The following two PDB files contain the same ligand and water in reverse
order. We use a mask to generate the groups here. You can substitute indices
from an external annotation after checking they refer to the topology
**after** any filtering. Use a nonempty list of zero-based positions for each
key. PDB atom serial numbers can differ from these positions.

Run ``python tutorial4_json_focus.py`` after downloading the script below.

.. literalinclude:: _static/tutorial4_json_focus.py
   :language: python

:download:`Download the JSON focus example <_static/tutorial4_json_focus.py>`

Verify the mapping
------------------

The JSON file contains ``{"sitea": [0], "siteb": [1]}``. The selected atom
changes index, yet both centers are ``[3, 1, 0]`` in angstroms.

Nearl looks up ``utils.get_pdbcode(traj.identity)``, which lowercases the
identity and applies known PDB code replacements. When using a loader, check
the identity on the loaded trajectory itself. It may be a full file path.
Check for missing keys and collisions after normalization. Keep the JSON
file accessible throughout ``run()``, as the engine reads it while processing
each trajectory.
