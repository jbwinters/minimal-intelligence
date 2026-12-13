"""C++ rollout bindings. Importing this module does not require a native build."""

import os
from ctypes import CDLL, c_int, c_void_p
from functools import cache
from pathlib import Path

import numpy as np

BUILD = Path(os.environ.get("MOTION_BUILD", Path.home() / "scratch/minimal-intelligence-motion"))

# The kernels take contiguous NumPy buffers, plus optional pointers (NULL for
# unrequested traces). Output buffers are allocated by the Python caller.
F64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
I32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
U64 = np.ctypeslib.ndpointer(np.uint64, flags="C_CONTIGUOUS")
U8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
SIGNATURES = {
    "walk": (c_int, c_int, c_int, F64, c_int, c_int, I32, c_int, F64, c_void_p),
    "organism": (
        c_int,
        c_int,
        c_int,
        F64,
        c_int,
        c_int,
        I32,
        c_int,
        F64,
        c_void_p,
        c_void_p,
        c_int,
    ),
    "encounter": (c_int, F64, c_int, c_int, I32, c_int, c_int, I32, I32, I32, c_int),
    "intervene": (c_int, c_int, F64, c_int, c_int, I32, I32),
    "alternatives": (c_int, F64, c_int, c_int, I32, c_int, I32, I32),
    "binary_search_scores": (c_int, c_int, U8, c_int, I32, I32),
    "shared_scores": (c_int, c_int, U8, c_int, U64, I32),
}


@cache
def kernel(library: str, symbol: str):
    """Bind a rollout once, including the two builds of the organism kernel."""
    path = BUILD / f"{library}.so"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run 'sh motion/build.sh' from the project root.")
    func = getattr(CDLL(str(path)), symbol)
    func.argtypes = SIGNATURES[symbol]
    func.restype = c_int
    return func
