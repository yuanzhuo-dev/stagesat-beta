"""StageSAT solver entry point and bindings to the generated C objectives.

_search.py controls the stages and restarts. The included Cython kernels share
the function pointer types below and compile into the same extension.
"""

import os
import sys
import time
import warnings

import numpy as np
cimport numpy as cnp
from cpython.pycapsule cimport PyCapsule_GetPointer

if __package__:
    from ._search import Search, _ZeroFound, BasinHoppingCallback, noop_min
else:  # Direct import of the in-place extension from src/optimization.
    from _search import Search, _ZeroFound, BasinHoppingCallback, noop_min

ctypedef double (*R_c_fn)(const double*) noexcept nogil
ctypedef void (*R_vec_c_fn)(const double*, double*) noexcept nogil

warnings.filterwarnings('ignore', category=RuntimeWarning)

sys.path.insert(0, os.path.join(os.getcwd(), "build/R_ulp"))
import foo_ulp
sys.path.insert(0, os.path.join(os.getcwd(), "build/R_square"))
import foo_square
sys.path.insert(0, os.path.join(os.getcwd(), "build/R_verify"))
import foo_verify


# Public helpers use the original zero-based scaling index.
def tr_help(cnp.ndarray X):
    return np.atleast_1d(X)


cpdef cnp.ndarray scale(cnp.ndarray X, int i):
    return X ** (i + 1)


def R_quick(cnp.ndarray X, int i, f):
    return f(*scale(X, i))


cdef inline cnp.ndarray _as_vector(values, int dim):
    """Ensure a raw C pointer can safely read exactly dim doubles."""
    cdef cnp.ndarray arr
    if (isinstance(values, np.ndarray) and values.ndim == 1
            and values.dtype == np.float64 and values.flags.c_contiguous):
        arr = values
    else:
        arr = np.ascontiguousarray(values, dtype=np.float64).ravel()
    if arr.shape[0] != dim:
        raise ValueError(f"Expected {dim} coordinates, got {arr.shape[0]}")
    return arr


include "objectives.pxi"
include "gauss_newton.pxi"


cdef class _Problem:
    """Bind the generated functions and precision mask."""
    cdef readonly int dim
    cdef readonly dict anchors
    cdef readonly bint can_refine, has_linear_proj
    cdef int n_res
    cdef R_c_fn square_fn, ulp_fn, exact_ulp_fn, verify_fn
    cdef R_vec_c_fn residual_fn
    cdef cnp.ndarray f32, f64

    def __init__(self):
        self.dim = foo_square.dim
        self.anchors = getattr(foo_ulp, "anchors", {})
        self.has_linear_proj = bool(getattr(foo_ulp, "has_linear_proj", 0))
        self.square_fn = <R_c_fn>PyCapsule_GetPointer(foo_square.R_c_capsule, "R_c")
        self.ulp_fn = <R_c_fn>PyCapsule_GetPointer(foo_ulp.R_c_capsule, "R_c")
        exact_cap = getattr(foo_ulp, "R_exact_c_capsule", None)
        self.exact_ulp_fn = (<R_c_fn>PyCapsule_GetPointer(exact_cap, "R_c")
                             if exact_cap is not None else self.ulp_fn)
        self.verify_fn = <R_c_fn>PyCapsule_GetPointer(foo_verify.R_c_capsule, "R_c")
        self.n_res = getattr(foo_square, "n_res", 0)
        residuals = getattr(foo_square, "R_vec_c_capsule", None)
        self.can_refine = residuals is not None and self.n_res > 0 and self.dim >= 2
        if self.can_refine:
            self.residual_fn = <R_vec_c_fn>PyCapsule_GetPointer(residuals, "R_vec_c")

        mask = np.load("build/f32_mask.npy")
        if mask.shape != (self.dim,) or mask.dtype != np.bool_ or foo_ulp.dim != self.dim:
            raise ValueError("Precision mask and generated objectives must agree on dimension")
        self.f32 = np.flatnonzero(mask).astype(np.int64)
        self.f64 = np.flatnonzero(~mask).astype(np.int64)

    def ulp(self, x):
        cdef cnp.ndarray point = _as_vector(x, self.dim)
        cdef double score
        with nogil:
            score = self.ulp_fn(<const double*>point.data)
        return score

    def exact_ulp(self, x):
        cdef cnp.ndarray point = _as_vector(x, self.dim)
        cdef double score
        with nogil:
            score = self.exact_ulp_fn(<const double*>point.data)
        return score

    def verify(self, x):
        cdef cnp.ndarray point = _as_vector(x, self.dim)
        cdef double score
        with nogil:
            score = self.verify_fn(<const double*>point.data)
        return score

    def square_objective(self, int power):
        cdef _ScaledObj objective = _ScaledObj(power)
        objective.configure(self.dim, self.square_fn, self.verify_fn)
        return objective

    def neighborhood(self, center):
        cdef _UlpNearObj objective = _UlpNearObj(_as_vector(center, self.dim), self.f32, self.f64)
        objective.configure(self.dim, self.ulp_fn, self.verify_fn)
        return objective

    def exact_neighborhood(self, center):
        cdef _UlpNearObj objective = _UlpNearObj(_as_vector(center, self.dim), self.f32, self.f64)
        objective.configure(self.dim, self.exact_ulp_fn, self.verify_fn)
        return objective

    def gauss_newton(self, x):
        if not self.can_refine:
            raise ValueError("Gauss–Newton requires a residual vector and at least two variables")
        return _log_space_gauss_newton(
            _as_vector(x, self.dim), self.residual_fn, self.verify_fn,
            self.n_res,
        )


def mcmc(args):
    """Return the best assignment, its ULP score, and solve CPU time."""
    start = time.process_time()
    x, ulp = Search(_Problem(), args).run()
    return x, ulp, time.process_time() - start
