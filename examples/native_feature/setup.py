from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    py_modules=["nearl_example_count"],
    ext_modules=[Pybind11Extension("_nearl_count", ["count.cpp"], cxx_std=17)],
)
