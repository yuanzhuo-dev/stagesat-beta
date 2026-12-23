# Log-space refinement for problems with a vector of relaxed residuals.
import scipy.linalg as la
from libc.math cimport exp, isfinite
from libc.stdint cimport uint8_t


cdef inline double _log_scale(double base, double offset) noexcept nogil:
    # Cap the exponent to keep trial steps in a useful numerical range.
    if offset > 30.0:
        offset = 30.0
    elif offset < -30.0:
        offset = -30.0
    return base * exp(offset)


cdef void _z_to_x_c(
        const double* x0,
        const uint8_t* nz,
        const double* z,
        double* x_out,
        int dim) noexcept nogil:
    cdef int k
    for k in range(dim):
        # Multiplication cannot move a zero coordinate, so perturb it additively.
        if nz[k]:
            x_out[k] = _log_scale(x0[k], z[k])
        else:
            x_out[k] = x0[k] + z[k]


cdef void _eval_jac_log_c(
        R_vec_c_fn fn,
        const double* x0,
        const uint8_t* nz,
        const double* z,
        const double* r0,
        double* x_buf,
        double* r_pert,
        double* J_out,
        int dim,
        int m,
        double eps) noexcept nogil:
    cdef int j, k
    cdef double old_xj, val
    cdef double inv_eps = 1.0 / eps

    _z_to_x_c(x0, nz, z, x_buf, dim)
    for j in range(dim):
        old_xj = x_buf[j]
        if nz[j]:
            x_buf[j] = _log_scale(x0[j], z[j] + eps)
        else:
            x_buf[j] = x0[j] + z[j] + eps
        fn(x_buf, r_pert)
        for k in range(m):
            val = (r_pert[k] - r0[k]) * inv_eps
            J_out[k * dim + j] = val if isfinite(val) else 0.0
        x_buf[j] = old_xj


cdef class _LogSpace:
    """Own the scratch arrays shared by residual and finite-difference evaluations."""
    cdef R_vec_c_fn residual_fn
    cdef cnp.ndarray base, nonzero, x, perturbed, jacobian
    cdef int dim, m

    def __init__(self, cnp.ndarray base, int m):
        self.dim = base.shape[0]
        self.m = m
        self.base = base
        self.nonzero = (np.abs(base) > 1e-30).astype(np.uint8)
        self.x = np.empty(self.dim)
        self.perturbed = np.empty(m)
        self.jacobian = np.empty((m, self.dim))

    cdef void decode(self, cnp.ndarray z) noexcept nogil:
        _z_to_x_c(<double*>self.base.data, <uint8_t*>self.nonzero.data,
                  <double*>z.data, <double*>self.x.data, self.dim)

    cdef double evaluate(self, cnp.ndarray z, cnp.ndarray residual):
        with nogil:
            self.decode(z)
            self.residual_fn(<double*>self.x.data, <double*>residual.data)
        return 0.5 * float(np.dot(residual, residual))

    cdef void differentiate(self, cnp.ndarray z, cnp.ndarray residual) noexcept nogil:
        _eval_jac_log_c(
            self.residual_fn, <double*>self.base.data, <uint8_t*>self.nonzero.data,
            <double*>z.data, <double*>residual.data, <double*>self.x.data,
            <double*>self.perturbed.data, <double*>self.jacobian.data,
            self.dim, self.m, 1e-7,
        )


cdef tuple _factor_jacobian(J, residual):
    """Normalize active rows so one large residual cannot dominate the step."""
    norms = np.linalg.norm(J, axis=1)
    active = (norms > 1e-30) | (np.abs(residual) > 0.0)
    if not np.any(active):
        return None
    weights = np.where(norms[active] > 1e-30, norms[active], 1.0)
    try:
        U, s, Vt = la.svd(J[active] / weights[:, None], full_matrices=False, check_finite=False)
    except (ValueError, la.LinAlgError):
        return None
    if s.size == 0 or not isfinite(s[0]) or s[0] == 0.0:
        return None
    return active, weights, U, s, Vt


cdef cnp.ndarray _trial_point(z, step, double magnitude):
    if magnitude > 3.0:
        step = step * (3.0 / magnitude)
    return np.ascontiguousarray(z + step, dtype=np.float64)


cdef tuple _damped_step(_LogSpace space, z, residual, double merit, double damping):
    """Try successively stronger damping, reusing one SVD for all trial steps."""
    factors = _factor_jacobian(space.jacobian, residual)
    if factors is None:
        return None
    active, weights, U, s, Vt = factors
    projected = -(U.T @ (residual[active] / weights))
    cdef double largest = s[0]
    cdef double mu, magnitude, candidate_merit, trial_merit
    cdef int attempt, correction
    cdef cnp.ndarray candidate_r = np.empty(space.m)
    cdef cnp.ndarray trial_r = np.empty(space.m)

    for attempt in range(15):
        mu = damping * largest
        filt = s / (s * s + mu * mu)
        step = Vt.T @ (filt * projected)
        if not np.all(np.isfinite(step)):
            damping *= 5.0
            continue
        magnitude = np.max(np.abs(step))
        if magnitude == 0.0:
            break
        candidate = _trial_point(z, step, magnitude)
        candidate_merit = space.evaluate(candidate, candidate_r)

        # Chord iterations use the same Jacobian until the residual stops falling.
        for correction in range(10):
            if not isfinite(candidate_merit):
                break
            step = Vt.T @ (filt * (U.T @ (-candidate_r[active] / weights)))
            if not np.all(np.isfinite(step)):
                break
            magnitude = np.max(np.abs(step))
            if magnitude == 0.0:
                break
            trial = _trial_point(candidate, step, magnitude)
            trial_merit = space.evaluate(trial, trial_r)
            if not isfinite(trial_merit) or trial_merit >= candidate_merit:
                break
            candidate, candidate_merit = trial, trial_merit
            candidate_r, trial_r = trial_r, candidate_r

        if isfinite(candidate_merit) and candidate_merit < merit:
            return candidate, candidate_r, candidate_merit, max(1e-13, damping * 0.3)
        damping *= 3.0
        if damping > 1e4:
            break
    return None


cdef cnp.ndarray _log_space_gauss_newton(
        cnp.ndarray base, R_vec_c_fn residual_fn, R_c_fn verify_fn,
        int m, int max_iters=150):
    """Refine coupled variables using damped Gauss–Newton in log coordinates."""
    cdef _LogSpace space = _LogSpace(base, m)
    space.residual_fn = residual_fn
    cdef cnp.ndarray z = np.zeros(space.dim)
    cdef cnp.ndarray residual = np.empty(m)
    cdef double merit = space.evaluate(z, residual)
    cdef double damping = 1e-6
    cdef double previous, ver
    cdef int iteration

    if not np.all(np.isfinite(residual)):
        return base
    for iteration in range(max_iters):
        if not isfinite(merit) or merit < 1e-30:
            break
        with nogil:
            space.differentiate(z, residual)
        accepted = _damped_step(space, z, residual, merit, damping)
        if accepted is None:
            break

        previous = merit
        z, residual, merit, damping = accepted
        # The last trial in the scratch buffer may have been rejected.
        with nogil:
            space.decode(z)
            ver = verify_fn(<double*>space.x.data)
        if ver == 0.0:
            raise _ZeroFound(space.x)
        if previous - merit < 1e-6 * previous:
            break

    space.decode(z)
    return space.x
