"""Run offline tutorials in CPU CI. Opt into the public data and CUDA locally."""

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "source"
OFFLINE = (
    "tutorial2_customize_traj.py",
    "tutorial3_focus.py",
    "tutorial4_json_focus.py",
    "tutorial5_train.py",
    "static_pdb_featurization.py",
)
DATA = "tutorial1_feature_customize.py"
CUDA = ("quick_start.py", "dynamic_features.py")


def test_tutorial_sources():
    index = (DOCS / "index.rst").read_text().splitlines()
    for i, script in enumerate((DATA, *OFFLINE), 1):
        assert f"   tutorial{i}" in index
        check_source(f"tutorial{i}", script)
    check_source("quick_start", CUDA[0])
    check_source("intro_dynfeat", CUDA[1])


def check_source(page, script):
    text = (DOCS / f"{page}.rst").read_text()
    assert "TO BE ADDED" not in text.upper()
    assert f".. literalinclude:: _static/{script}" in text
    assert f"<_static/{script}>" in text
    path = DOCS / "_static" / script
    compile(path.read_text(), str(path), "exec")


def run_script(tmp_path, script, *args):
    env = dict(os.environ, OMP_NUM_THREADS="1", TMPDIR=str(tmp_path))
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    if "NEARL_EXAMPLE_DIR" in env:
        env["NEARL_EXAMPLE_DIR"] = str(Path(env["NEARL_EXAMPLE_DIR"]).resolve())
    subprocess.run(
        [sys.executable, str(script), *args],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=180,
    )


@pytest.mark.parametrize("script", OFFLINE)
def test_offline_tutorial(tmp_path, script):
    run_script(tmp_path, DOCS / "_static" / script)


@pytest.mark.skipif(not os.getenv("NEARL_EXAMPLE_DIR"), reason="requires example data")
def test_contacts(tmp_path):
    run_script(tmp_path, DOCS / "_static" / DATA)


@pytest.mark.skipif(
    os.getenv("NEARL_DOCS_CUDA") != "1" or not os.getenv("NEARL_EXAMPLE_DIR"),
    reason="requires CUDA and example data",
)
def test_cuda_examples(tmp_path):
    readme = (ROOT / "README.rst").read_text()
    block = readme.split(".. code-block:: python\n", 1)[1]
    code = re.split(r"^\S", block, maxsplit=1, flags=re.MULTILINE)[0]
    assert "engine.run()" in code
    script = tmp_path / "readme.py"
    script.write_text(textwrap.dedent(code))
    run_script(tmp_path, script)
    for name in CUDA:
        run_script(tmp_path, DOCS / "_static" / name)
    run_script(tmp_path, DOCS / "_static" / OFFLINE[-1], "--cuda")


def test_train_on_saved_grids(tmp_path):
    output = tmp_path / "sites.h5"
    run_script(tmp_path, DOCS / "_static" / OFFLINE[-1], "--output", output)
    run_script(tmp_path, DOCS / "_static" / "tutorial5_train.py", "--features", output)
