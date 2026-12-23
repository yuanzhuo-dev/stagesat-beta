# Coordinate transforms and allocation-free SciPy objective calls.
from libc.math cimport llround
from libc.stdint cimport uint64_t, uint32_t, int64_t, int32_t
from libc.string cimport memcpy


cdef inline double _pow_int(double v, int p) noexcept nogil:
    if p == 1:
        return v
    if p == 2:
        return v * v
    if p == 3:
        return v * v * v
    cdef double res = 1.0
    cdef double base = v
    cdef int e = p
    while e > 0:
        if e & 1:
            res *= base
        base *= base
        e >>= 1
    return res


cdef inline double nth_fp(long long n, double x) noexcept nogil:
    """Get the nth floating point number from x (consistent with ordered_bits, preserving -0.0)."""
    cdef uint64_t bits, ordered, step
    cdef double result
    memcpy(&bits, &x, sizeof(double))
    if (bits & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL:
        return x
    ordered = ~bits if (bits & 0x8000000000000000ULL) else (bits ^ 0x8000000000000000ULL)
    if n >= 0:
        step = <uint64_t> n
        ordered = 0xfff0000000000000ULL if (ordered >= 0xfff0000000000000ULL or 0xfff0000000000000ULL - ordered <= step) else ordered + step
    else:
        step = <uint64_t> (-n)
        ordered = 0x000fffffffffffffULL if (ordered <= 0x000fffffffffffffULL or ordered - 0x000fffffffffffffULL <= step) else ordered - step
    bits = (ordered ^ 0x8000000000000000ULL) if (ordered & 0x8000000000000000ULL) else ~ordered
    memcpy(&result, &bits, sizeof(double))
    return result


cdef inline float nth_fp32(long n, float x) noexcept nogil:
    """Get the nth float32 from x (consistent with ordered_bits_f32, preserving -0.0f)."""
    cdef uint32_t bits, ordered
    cdef int64_t m
    cdef float result
    memcpy(&bits, &x, sizeof(float))
    if (bits & 0x7fffffffU) > 0x7f800000U:
        return x
    ordered = ~bits if (bits & 0x80000000U) else (bits ^ 0x80000000U)
    m = <int64_t> ordered + <int64_t> n
    if m < 0x007fffffLL:
        m = 0x007fffffLL
    elif m > 0xff800000LL:
        m = 0xff800000LL
    ordered = <uint32_t> m
    bits = (ordered ^ 0x80000000U) if (ordered & 0x80000000U) else ~ordered
    memcpy(&result, &bits, sizeof(float))
    return result


cdef void _apply_offsets(
        const double* offsets, const double* center, double* out,
        const int64_t[::1] f32, const int64_t[::1] f64) noexcept nogil:
    """Move each coordinate by a rounded number of ULPs at its own precision."""
    cdef Py_ssize_t k, idx
    for k in range(f32.shape[0]):
        idx = f32[k]
        out[idx] = nth_fp32(<long>llround(offsets[idx]), <float>center[idx])
    for k in range(f64.shape[0]):
        idx = f64[k]
        out[idx] = nth_fp(llround(offsets[idx]), center[idx])


cpdef cnp.ndarray transform_fp_separated(
        cnp.ndarray[cnp.float64_t, ndim=1] N,
        cnp.ndarray[cnp.float64_t, ndim=1] sp3,
        cnp.ndarray[cnp.int64_t, ndim=1] f32_positions,
        cnp.ndarray[cnp.int64_t, ndim=1] f64_positions):
    cdef cnp.ndarray offsets = np.ascontiguousarray(N)
    cdef cnp.ndarray center = np.ascontiguousarray(sp3)
    cdef cnp.ndarray result = np.empty(N.shape[0], dtype=np.float64)
    _apply_offsets(<double*>offsets.data, <double*>center.data, <double*>result.data,
                   np.ascontiguousarray(f32_positions), np.ascontiguousarray(f64_positions))
    return result


cdef class _Objective:
    """Reuse a single scratch buffer. Only copy coordinates when returning a point."""
    cdef R_c_fn fn, verify_zero
    cdef int dim
    cdef cnp.ndarray buffer

    cdef void configure(self, int dim, R_c_fn fn, R_c_fn verify_zero):
        self.dim = dim
        self.fn = fn
        self.verify_zero = verify_zero
        self.buffer = np.empty(dim, dtype=np.float64)

    cdef const double* _coordinates(self, const double* x) noexcept nogil:
        return x

    def __call__(self, values):
        cdef cnp.ndarray arr = _as_vector(values, self.dim)
        cdef const double* point
        cdef double score
        cdef bint solved
        cdef cnp.ndarray solution

        if self.fn == NULL:
            raise RuntimeError("Objective has no evaluation function")

        with nogil:
            point = self._coordinates(<const double*>arr.data)
            score = self.fn(point)
            # A zero square loss can be a rounding artifact. Confirm it in ULPs.
            solved = score == 0.0 and (self.verify_zero == NULL or self.verify_zero(point) == 0.0)

        if solved:
            solution = np.empty(self.dim, dtype=np.float64)
            memcpy(solution.data, point, self.dim * sizeof(double))
            raise _ZeroFound(solution)
        return score


cdef class _ScaledObj(_Objective):
    cdef int power

    def __init__(self, int power):
        self.power = power

    cdef const double* _coordinates(self, const double* x) noexcept nogil:
        cdef double* out = <double*>self.buffer.data
        cdef int k
        if self.power == 1:
            return x
        for k in range(self.dim):
            out[k] = _pow_int(x[k], self.power)
        return out


cdef class _UlpNearObj(_Objective):
    cdef cnp.ndarray center
    cdef const int64_t[::1] f32, f64

    def __init__(self, center, f32, f64):
        self.center = center
        self.f32 = f32
        self.f64 = f64

    cdef const double* _coordinates(self, const double* offsets) noexcept nogil:
        cdef double* out = <double*>self.buffer.data
        _apply_offsets(offsets, <const double*>self.center.data, out, self.f32, self.f64)
        return out

    def point(self, offsets):
        """Decode the optimizer's final offsets using the same transform as evaluation."""
        cdef cnp.ndarray arr = _as_vector(offsets, self.dim)
        self._coordinates(<const double*>arr.data)
        return self.buffer.copy()
