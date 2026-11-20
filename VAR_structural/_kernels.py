"""Double-precision numba kernels for the q(h_j) Newton-Laplace step (shared by SVL and VI).

Also returns log|P| of the Laplace precision (sum log D of P = L D L^T),
used only by the optional VI ELBO.

Same algorithm and floating-point rules as the full-data VI
(varsv_rw_clean/code/_vi_kernels.py: laplace_core, stable_newton_fallback.py):

  f(h) = 0.5 * [ (h_0 - m0)^2 / v0
                 + sum_t { h_t + R_t exp(-h_t) + c (h_t - h_{t-1})^2 } ],
  c = E[1/psi]; f is the NEGATIVE log coordinate density (Proposition 4).
  P = Hessian of f (= -H) is symmetric tridiagonal: diagonal `diag`,
  constant off-diagonal -c.

* Newton direction from P = L D L^T (L unit lower bidiagonal); the
  factorisation and the forward substitution share one O(n) pass.
* Armijo backtracking (c1 = 1e-4, halving, <= 60 trials, 8 eps (1+|f|) slack).
* Stop when max|grad| <= tol or max|step| <= tol (1 + max|h|).
* The covariance band of P^{-1} at the mode (diagonal and first
  off-diagonal) is obtained by selected inversion from the final factorisation.
* Work arrays are allocated once per call; an accepted trial point's gradient
  and Hessian diagonal are reused for the next Newton iteration.
* No fastmath. nogil=True so that the d rows can run in threads.
"""
import math
import numpy as np
from numba import njit

_LOGMAX = float(np.log(np.finfo(np.float64).max))
_EPS = float(np.finfo(np.float64).eps)
ITER_LIMIT_MSG = 'Log-volatility Newton reached its iteration limit.'


@njit(cache=True, nogil=True)
def selected_inverse(dd, ell):
    """diag and first off-diagonal of P^{-1} from P = L diag(dd) L^T (Takahashi)."""
    n = dd.size
    v, c = np.empty(n), np.empty(n - 1)
    v[n - 1] = 1.0 / dd[n - 1]
    for i in range(n - 2, -1, -1):
        c[i] = -ell[i] * v[i + 1]
        v[i] = 1.0 / dd[i] + ell[i] * ell[i] * v[i + 1]
    return v, c


@njit(cache=True, nogil=True)
def _amax(x):
    ans = 0.0
    for i in range(x.size):
        ans = max(ans, abs(x[i]))
    return ans


@njit(cache=True, nogil=True)
def _fill_objective_grad_diag(h, log_R, c, m0, v0, g, diag):
    """f(h) with gradient and Hessian diagonal into owned buffers; inf if rejected."""
    n = h.size
    delta = h[1] - h[0]
    g[0] = (h[0] - m0) / v0 - c * delta
    diag[0] = 1.0 / v0 + c
    value = (h[0] - m0) * (h[0] - m0) / v0
    for i in range(1, n):
        logterm = log_R[i - 1] - h[i]
        if logterm > _LOGMAX - 2 or not math.isfinite(h[i]):
            return np.inf
        term = math.exp(logterm)          # R_t = 0 -> log_R = -inf -> term = 0
        delta = h[i] - h[i - 1]
        value += h[i] + term + c * delta * delta
        g[i] = c * delta + 0.5 * (1.0 - term)
        diag[i] = c + 0.5 * term
        if i < n - 1:
            g[i] -= c * (h[i + 1] - h[i])
            diag[i] += c
    return 0.5 * value


@njit(cache=True, nogil=True)
def _ldl_step_into(diag, off, g, dd, ell, step):
    """P = L D L^T and step = -P^{-1} g; factorisation fused with forward pass."""
    n = diag.size
    dd[0] = diag[0]
    if not math.isfinite(dd[0]) or dd[0] <= 0:
        raise ValueError('Non-positive tridiagonal LDL pivot.')
    step[0] = -g[0]
    for i in range(n - 1):
        ell[i] = off / dd[i]
        dd[i + 1] = diag[i + 1] - ell[i] * off
        if not math.isfinite(dd[i + 1]) or dd[i + 1] <= 0:
            raise ValueError('Non-positive tridiagonal LDL pivot.')
        step[i + 1] = -g[i + 1] - ell[i] * step[i]
    step[n - 1] /= dd[n - 1]
    for i in range(n - 2, -1, -1):
        step[i] = step[i] / dd[i] - ell[i] * step[i + 1]


@njit(cache=True, nogil=True)
def _objective_difference(h, proposal, log_R, c, m0, v0):
    """f(proposal) - f(h) by the exact expm1 identity, Kahan-summed (fallback)."""
    s0 = proposal[0] - h[0]
    total = ((2 * (h[0] - m0) + s0) * s0) / v0
    compensation = 0.0
    for i in range(1, h.size):
        s = proposal[i] - h[i]
        hs = h[i] - h[i - 1]
        ds = s - (proposal[i - 1] - h[i - 1])
        power = log_R[i - 1] - h[i]
        if power > _LOGMAX - 2 or -s > _LOGMAX - 2:
            return np.inf
        rr = math.exp(power)
        value = s + rr * math.expm1(-s) + c * (2 * hs + ds) * ds
        y = value - compensation
        t = total + y
        compensation = (t - total) - y
        total = t
    return 0.5 * total


@njit(cache=True, nogil=True)
def laplace_core(R, c, m0, v0, initial, tol, max_iter, stable):
    """Newton-Laplace for one block h_{t_{b-1}:t_b}.

    stable=False: Armijo on f(proposal) <= f(h) + ...   (laplace_core)
    stable=True : Armijo on the expm1 difference           (stable fallback)
    Returns mode, marginal variances, adjacent covariances, steps, max|grad|, log|P|.
    """
    h = initial.copy()
    n = h.size
    log_R = np.empty(R.size)
    for i in range(R.size):
        log_R[i] = math.log(R[i]) if R[i] > 0 else -np.inf
    proposal = np.empty(n)
    g, diag, dd, ell = np.empty(n), np.empty(n), np.empty(n), np.empty(n - 1)
    step = np.empty(n)
    obj = _fill_objective_grad_diag(h, log_R, c, m0, v0, g, diag)
    if not math.isfinite(obj):
        raise ValueError('Nonfinite current log-volatility objective.')
    n_steps = 0
    converged = False
    for it in range(max_iter):
        _ldl_step_into(diag, -c, g, dd, ell, step)
        if _amax(g) <= tol or _amax(step) <= tol * (1 + _amax(h)):
            converged = True
            break
        slope = np.dot(g, step)
        if not math.isfinite(slope) or slope >= 0:
            raise ValueError('Newton direction is not a finite descent direction.')
        alpha = 1.0
        accepted = False
        for backtrack in range(60):
            for i in range(n):
                proposal[i] = h[i] + alpha * step[i]
            candidate = _fill_objective_grad_diag(proposal, log_R, c, m0, v0, g, diag)
            roundoff = 8 * _EPS * (1 + abs(obj))
            if stable:
                dif = _objective_difference(h, proposal, log_R, c, m0, v0)
                ok = (math.isfinite(candidate) and math.isfinite(dif)
                      and dif <= 1e-4 * alpha * slope + roundoff)
            else:
                ok = (math.isfinite(candidate)
                      and candidate <= obj + 1e-4 * alpha * slope + roundoff)
            if ok:
                old = h
                h = proposal
                proposal = old
                obj = candidate
                n_steps += 1
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            raise ValueError('Log-volatility Armijo line search failed.')
    if not converged:
        # last accepted point: fresh g/diag, factorise and check
        _ldl_step_into(diag, -c, g, dd, ell, step)
        converged = (_amax(g) <= tol or _amax(step) <= tol * (1 + _amax(h)))
    if not converged:
        raise ValueError('Log-volatility Newton reached its iteration limit.')
    v, adj = selected_inverse(dd, ell)       # dd, ell: factorisation at the mode
    for i in range(v.size):
        if not math.isfinite(v[i]) or v[i] <= 0:
            raise ValueError('Invalid selected covariance entries.')
    logdet = 0.0
    for i in range(dd.size):
        logdet += math.log(dd[i])
    return h, v, adj, n_steps, _amax(g), logdet


def warmup():
    """Compile (or load cached) kernels once."""
    r, h = np.ones(3), np.zeros(4)
    laplace_core(r, 50., 0., .01, h, 1e-8, 100, False)
    laplace_core(r, 50., 0., .01, h, 1e-8, 100, True)
