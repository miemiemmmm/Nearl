"""Find the Open Babel build used by the active Linux Python bindings."""

import os
import subprocess
import sys
from pathlib import Path

import openbabel


def main():
    package = Path(openbabel.__file__).resolve().parent
    root = Path(
        os.environ.get("OPENBABEL_ROOT")
        or (package if (package / "include/openbabel3").is_dir() else sys.prefix)
    ).resolve()
    library = root / "lib/libopenbabel.so"
    if (
        not library.is_file()
        or not (root / "include/openbabel3/openbabel/mol.h").is_file()
    ):
        raise SystemExit(f"Missing Open Babel library or headers under {root}")
    # Both conda and PyPI can provide the same SONAME and version, yet
    # OBReleaseVersion returns a std::string with a different libstdc++ ABI.
    symbols = subprocess.check_output(
        ["nm", "-D", "-C", "--defined-only", str(library)], text=True
    )
    if "OpenBabel::OBReleaseVersion[abi:cxx11]()" in symbols:
        abi = 1
    elif "OpenBabel::OBReleaseVersion()" in symbols:
        abi = 0
    else:
        raise SystemExit(f"Cannot identify the libstdc++ ABI of {library}")
    print(root, abi, sep="\n")


if __name__ == "__main__":
    main()
