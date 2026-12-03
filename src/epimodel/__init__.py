"""SEIR + ML modeling of war-related epidemic risk in Ukraine."""

import os

# Single-threaded BLAS/OpenMP: thread count must not influence floating-point reduction order.
# Must run before numpy is imported anywhere.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "1")
