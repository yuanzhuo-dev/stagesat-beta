"""Search policy for single-threaded solving. The compiled problem supplies the objectives."""

import random

import numpy as np
import scipy.optimize as op


class _ZeroFound(Exception):
    """An objective found an exact solution during a SciPy call."""

    def __init__(self, x):
        self.x = x


class BasinHoppingCallback:
    def __init__(self, threshold=-1.0):
        self.threshold = threshold

    def __call__(self, x, f, accepted):
        return f == 0 or (self.threshold > 0 and f < self.threshold)


def noop_min(fun, x0, args, **options):
    return op.OptimizeResult(x=x0, fun=fun(x0), success=True, nfev=1)


def _scaled_point(result, power, anchors):
    """Map SciPy's optimizer coordinates back to a one-dimensional assignment."""
    x = np.atleast_1d(result.x) ** power
    # Squared errors can underflow far from the exact ULP targets.
    for index, value in anchors.items():
        x[index] = value
    return x


def _inverse_scale(x, power):
    """Invert an odd power without losing the sign of negative coordinates."""
    if power == 1:
        return x.copy()
    if power == 3:
        return np.cbrt(x)
    return np.sign(x) * (np.abs(x) ** (1.0 / power))


_DEFAULT_POWERS = (1, 3, 5, 2, 7, 9, 11, 13)
_LARGE_POWERS = (3, 3, 1, 3, 3, 5)
_LARGE_STARTS = (0.8, 0.88, 0.90, 1.0, 0.75, 0.85, 0.70, 0.95, 0.60, 0.50)


def _starting_point(args, dim, restart):
    """Return a power and a starting point in the optimizer's coordinates."""
    base, noise = args.startPoint, 0.0
    if args.use_large:
        # Keep the first pass over _LARGE_STARTS deterministic, then add noise.
        power = _LARGE_POWERS[restart % len(_LARGE_POWERS)]
        if restart:
            base = _LARGE_STARTS[restart % len(_LARGE_STARTS)]
        if restart >= len(_LARGE_STARTS):
            noise = 0.05
    else:
        power = _DEFAULT_POWERS[restart % len(_DEFAULT_POWERS)]
        if restart >= len(_DEFAULT_POWERS):
            noise = 0.5 if random.random() < 0.2 else 0.1

    start = np.full(dim, base, dtype=np.float64)
    if noise:
        start += np.random.uniform(-noise, noise, dim)
    return power, start


class Search:
    """Track the best ULP score across restarts, independently of each stage's seed."""

    def __init__(self, problem, args):
        self.problem = problem
        self.args = args
        self.method = noop_min if args.method == 'noop_min' else args.method
        self.gate = args.round1_threshold
        if problem.can_refine:
            self.gate = max(self.gate, 1e-6)
        self.callback = BasinHoppingCallback()
        self.square_callback = BasinHoppingCallback(self.gate)
        self.best_x = np.zeros(problem.dim)
        self.best_ulp = float('inf')
        self.reached_neighbors = False

    def run(self):
        try:
            for restart in range(self.args.nStartOver):
                np.random.seed()
                power, start = _starting_point(self.args, self.problem.dim, restart)
                self._restart(power, start, restart / self.args.nStartOver)
        except _ZeroFound as solution:
            return solution.x, 0.0
        return self.best_x, self.best_ulp

    def _polish_exact(self, center):
        """Polish a rounded linear-projection hit using the exact DEQ ULP objective."""
        objective = self.problem.exact_neighborhood(center)
        options = None
        if self.args.method == 'powell':
            options = {'maxfev': 200 * min(500, max(50, self.problem.dim))}
        result = op.minimize(
            objective, np.zeros(self.problem.dim), method=self.method, options=options,
        )
        return objective.point(result.x), result.fun

    def _record(self, x, ulp, stage=None, square_loss=None):
        if ulp == 0:
            if self.problem.verify(x) == 0.0:
                raise _ZeroFound(x)
            if self.problem.has_linear_proj:
                x, ulp = self._polish_exact(x)
                if ulp == 0 and self.problem.verify(x) == 0.0:
                    raise _ZeroFound(x)
            if ulp == 0:
                ulp = max(self.problem.exact_ulp(x), 1.0)
        if ulp < self.best_ulp:
            self.best_x, self.best_ulp = x, ulp
            if stage and self.args.showResult:
                print(f"{stage} improved best ULP to {ulp} (round 1 loss {square_loss})")

    def _restart(self, power, start, progress):
        args = self.args
        # Keep the larger round 1 steps for late restarts with poor ULP scores.
        large_step = progress >= args.round2_activate and self.best_ulp > args.round2_threshold
        x, loss = self._continuous_search(start, power, large_step)
        ulp = self.problem.ulp(x)
        self._record(x, ulp)

        force = progress > args.round1_force and not self.reached_neighbors
        if loss >= self.gate and not force:
            return

        self.reached_neighbors = True
        if self.problem.can_refine:
            x = self._refine_and_snap(x, ulp, power)
        self._hop_neighbors(x, loss)

    def _continuous_search(self, start, power, large_step):
        """Minimize squared distance, skipping basin hopping near the gate."""
        args = self.args
        objective = self.problem.square_objective(power)
        result = op.minimize(objective, start, method=self.method)
        if result.fun >= self.gate and args.niter > 0:
            result = op.basinhopping(
                objective, np.atleast_1d(result.x), niter=args.niter,
                stepsize=1 if large_step else args.stepSize,
                minimizer_kwargs=dict(method=self.method), callback=self.square_callback,
            )
        if args.showResult:
            print(f"result (round 1) with i = {power - 1}:\n{result.fun}\n")
        return _scaled_point(result, power, self.problem.anchors), result.fun

    def _refine_and_snap(self, x, ulp, power):
        """Refine coupled variables, then snap back to the square objective."""
        refined = self.problem.gauss_newton(x)
        # An even power cannot represent negative coordinates.
        power = power if power % 2 else 1
        result = op.minimize(
            self.problem.square_objective(power), _inverse_scale(refined, power),
            method=self.method,
        )
        snapped = _scaled_point(result, power, self.problem.anchors)
        snap_ulp = self.problem.ulp(snapped)
        self._record(snapped, snap_ulp)

        neighbor, neighbor_ulp = self._local_neighbors(snapped, budget=100)
        if neighbor_ulp < ulp:
            return neighbor
        return snapped if snap_ulp < ulp else x

    def _local_neighbors(self, center, budget):
        """Probe integer ULP offsets with a bounded Powell evaluation budget."""
        objective = self.problem.neighborhood(center)
        options = None
        if self.args.method == 'powell':
            options = {'maxfev': budget * min(500, max(50, self.problem.dim))}
        result = op.minimize(
            objective, np.zeros(self.problem.dim), method=self.method, options=options,
        )
        x = objective.point(result.x)
        self._record(x, result.fun)
        return x, result.fun

    def _hop_neighbors(self, center, loss):
        if self.args.showTime:
            print("[stagesat] round 3")
        objective = self.problem.neighborhood(center)
        result = op.basinhopping(
            objective, np.zeros(self.problem.dim), niter=self.args.round3_niter,
            stepsize=self.args.round3_stepsize,
            minimizer_kwargs=dict(method=self.method), callback=self.callback,
        )
        self._record(objective.point(result.x), result.fun, "R3", loss)
