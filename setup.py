from pathlib import Path
from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension(
        "fast_lob_cpp",
        [str(Path("cpp") / "fast_lob.cpp")],
        cxx_std=17,
    ),
]

setup(
    name="fast_lob_cpp",
    version="0.1.0",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
