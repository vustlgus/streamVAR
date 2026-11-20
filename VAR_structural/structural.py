# ============================================================================
# Structural-form VAR-SV
# ============================================================================

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import time
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.linalg.lapack import dpotri
from scipy.special import digamma, gammaln

from _kernels import laplace_core, warmup, ITER_LIMIT_MSG

__all__ = ['strvi_structural_hetero', 'vi_structural_hetero', 'build_z', 'update_h',
           'NumericalError', 'warmup']
_LOG2PI = float(np.log(2 * np.pi))


class NumericalError(RuntimeError):
    """A numerical failure; the statistical target is not silently altered."""


# ============================================================================
# Helpers
# ============================================================================
def build_z(y_b, x_b, r, y_tail=None, x_tail=None):
    """Lagged design Z_t = (1, z_{t-1})

    With y_tail/x_tail (last r rows of the previous batch) the batch has
    nrow(y_b) targets, otherwise the first r rows are used as lags only.
    """
    p = 0 if x_b is None else x_b.shape[1]
    if y_tail is None:
        y_ext, x_ext = y_b, x_b
    else:
        y_ext = np.vstack([y_tail, y_b])
        x_ext = np.vstack([x_tail, x_b]) if p > 0 else None
    n_ext = y_ext.shape[0]
    idx_t = np.arange(r, n_ext)
    W = np.hstack([y_ext, x_ext]) if p > 0 else y_ext
    K_block = W.shape[1]
    Z = np.ones((idx_t.size, 1 + r * K_block))
    for ell in range(1, r + 1):
        Z[:, 1 + (ell - 1) * K_block:1 + ell * K_block] = W[idx_t - ell]
    return dict(Z=Z, y_target=y_ext[idx_t],
                y_tail=y_ext[n_ext - r:], x_tail=x_ext[n_ext - r:] if p > 0 else None)


def nonnegative(x, name):
    if not np.all(np.isfinite(x)):
        raise NumericalError(f'Nonfinite {name}.')
    eps = 1e-10 * max(1.0, float(np.max(np.abs(x), initial=0.0)))
    if np.min(x, initial=0.0) < -eps:
        raise NumericalError(f'Negative {name}; minimum={np.min(x):.3g}.')
    return np.maximum(x, 0.0)


def scaled_change(new, old):
    return float(np.max(np.abs(new - old) / (1.0 + np.abs(old)), initial=0.0))


def checked_exp(x, name):
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        v = np.exp(x)
    if not np.all(np.isfinite(v)) or not np.all(v > 0):
        raise NumericalError(f'{name} over/underflowed. Check data scaling and priors.')
    return v


def gaussian_from_natural(P, eta):
    """N(P^{-1} eta, P^{-1}) by one Cholesky of the symmetrised P.

    Returns mean, covariance, symmetrised precision, log|covariance|.
    """
    P = 0.5 * (P + P.T)
    if not np.all(np.isfinite(P)) or not np.all(np.isfinite(eta)):
        raise NumericalError('Nonfinite Gaussian natural parameters.')
    try:
        fact = cho_factor(P, lower=True, check_finite=False)
    except LinAlgError as exc:
        raise NumericalError('Coefficient precision is not numerically positive definite.') from exc
    mean = cho_solve(fact, eta, check_finite=False)
    inv, info = dpotri(fact[0], lower=1)
    if info != 0:
        raise NumericalError('Coefficient Cholesky inverse failed.')
    cov = np.tril(inv) + np.tril(inv, -1).T
    return mean, cov, P, -2.0 * float(np.log(np.diag(fact[0])).sum())


def _quad_diag(A, S):
    return np.einsum('ij,ij->i', A @ S, A)


def update_h(h_init, E_sq_res, E_inv_psi, mu0, sigma0_sq, max_iter=100, tol=1e-10):
    """Newton-Laplace for one block of h_j"""
    h_init = np.ascontiguousarray(h_init, dtype=float)
    R = np.ascontiguousarray(E_sq_res, dtype=float)
    if not np.all(np.isfinite(h_init)):
        raise NumericalError('initial h must be finite.')
    if not np.all(np.isfinite(R)) or np.any(R < 0):
        raise NumericalError('E_sq_res must be a finite nonnegative vector.')
    if not np.isfinite(E_inv_psi) or E_inv_psi <= 0:
        raise NumericalError('E[1/psi] must be positive and finite.')
    args = (R, float(E_inv_psi), float(mu0), float(sigma0_sq), h_init, float(tol), int(max_iter))
    fallback = False
    try:
        h, v, adj, steps, grad, logdet = laplace_core(*args, False)
    except ValueError as exc:
        if str(exc) != ITER_LIMIT_MSG:
            raise NumericalError(str(exc)) from exc
        fallback = True
        try:
            h, v, adj, steps, grad, logdet = laplace_core(*args, True)
        except ValueError as exc2:
            raise NumericalError(str(exc2)) from exc2
    return dict(mean=h, diag=v, off=adj, newton_steps=int(steps), grad_inf=float(grad),
                logdet_prec=float(logdet), fallback=fallback)


def _check_inputs(y, x, **positive):
    y = np.asarray(y, dtype=float)
    if y.ndim != 2 or not np.all(np.isfinite(y)):
        raise ValueError('y must be a finite (n, d) matrix.')
    if x is not None:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[0] != y.shape[0] or not np.all(np.isfinite(x)):
            raise ValueError('x must be finite with the same number of rows as y.')
        if x.shape[1] == 0:
            x = None
    for name, v in positive.items():
        if not np.isscalar(v) or not np.isfinite(v) or v <= 0:
            raise ValueError(f'{name} must be positive and finite.')
    return y, x


@contextmanager
def _row_map(n_jobs):
    """map over rows j, serial or in threads (identical results)."""
    if n_jobs and n_jobs > 1:
        pool = ThreadPoolExecutor(max_workers=n_jobs)
        try:
            yield lambda f, it: list(pool.map(f, it))
        finally:
            pool.shutdown()
    else:
        yield lambda f, it: list(map(f, it))


# ============================================================================
# Shared core
# ============================================================================
class _State:
    """Current variational factors of one block"""
    def __init__(self, d):
        self.theta_mu, self.theta_S, self.theta_P = [None] * d, [None] * d, [None] * d
        self.logdet_S = np.zeros(d)
        self.psi_a, self.psi_b = np.zeros(d), np.zeros(d)
        self.h_mu, self.h_diag, self.h_off = [None] * d, [None] * d, [None] * d
        self.h_logdet = np.zeros(d)
        self.newton_steps = 0
        self.newton_fallbacks = 0

    def set_h(self, j, upd):
        self.h_mu[j], self.h_diag[j], self.h_off[j] = upd['mean'], upd['diag'], upd['off']
        self.h_logdet[j] = upd['logdet_prec']
        self.newton_steps += upd['newton_steps']
        self.newton_fallbacks += upd['fallback']

    def E_v(self, j):
        return checked_exp((-self.h_mu[j] + 0.5 * self.h_diag[j])[1:], 'E[v]')


def _designs(Z, Y):
    return [np.hstack([Y[:, :j], Z]) if j > 0 else Z for j in range(Y.shape[1])]


def _expected_sq_res(U, y_j, mu, S):
    return nonnegative((y_j - U @ mu) ** 2 + _quad_diag(U, S), 'expected squared residuals')


def _init_ols(Z, Y, Us, tau, st, m0, v0, nr_tol, nr_max_iter, rmap):
    """Ridge-OLS initialization for full-VI"""
    T, d = Y.shape
    K = Z.shape[1]
    fact = cho_factor(Z.T @ Z + np.eye(K) / tau, lower=True)
    res0 = Y - Z @ cho_solve(fact, Z.T @ Y)

    def init_row(j):
        U = Us[j]
        s2 = max(float(np.mean(res0[:, j] ** 2)), 1e-6)
        P0 = U.T @ U / s2 + np.eye(U.shape[1]) / tau
        mu, S, _, ld = gaussian_from_natural(P0, U.T @ Y[:, j] / s2)
        R0 = _expected_sq_res(U, Y[:, j], mu, S)
        h0 = np.full(T + 1, np.log(max(float(np.mean(R0)), 1e-6)))
        h0[0] = m0[j]
        upd = update_h(h0, R0, st.psi_a[j] / st.psi_b[j], m0[j], v0[j], nr_max_iter, nr_tol)
        return mu, S, ld, upd
    for j, (mu, S, ld, upd) in enumerate(rmap(init_row, range(d))):
        st.theta_mu[j], st.theta_S[j], st.logdet_S[j] = mu, S, ld
        st.set_h(j, upd)


def _cavi(Y, Us, st, prec_prior, eta_prior, prior_psi_b, m0, v0, tol, max_iter,
          nr_tol, nr_max_iter, rmap, on_sweep=None):
    """Within-block CAVI"""
    d = Y.shape[1]
    E_v = [st.E_v(j) for j in range(d)]
    converged, max_delta, it = False, np.inf, 0

    def row(j):
        U, y_j, ev = Us[j], Y[:, j], E_v[j]
        # ---- q(theta~_j)  (Proposition 3) ----
        P = prec_prior[j] + U.T @ (ev[:, None] * U)
        eta = eta_prior[j] + U.T @ (ev * y_j)
        mu, S, P_sym, ld = gaussian_from_natural(P, eta)
        ch = max(scaled_change(mu, st.theta_mu[j]), scaled_change(S, st.theta_S[j]))
        # ---- q(psi_j) from the current q(h_j)  (Proposition 2) ----
        hd0, ho0 = st.h_diag[j], st.h_off[j]
        term1 = float(np.sum(np.diff(st.h_mu[j]) ** 2))
        term2 = float(np.sum(nonnegative(hd0[1:] + hd0[:-1] - 2 * ho0, 'increment variances')))
        b_new = prior_psi_b[j] + 0.5 * (term1 + term2)
        ch_psi = abs(b_new - st.psi_b[j]) / (1 + abs(st.psi_b[j]))
        # ---- q(h_j) with the new E[1/psi_j]  (Proposition 4, 5) ----
        R = _expected_sq_res(U, y_j, mu, S)
        upd = update_h(st.h_mu[j], R, st.psi_a[j] / b_new, m0[j], v0[j],
                       nr_max_iter, nr_tol)
        ch = max(ch, ch_psi, scaled_change(upd['mean'], st.h_mu[j]),
                 scaled_change(upd['diag'], st.h_diag[j]), scaled_change(upd['off'], st.h_off[j]))
        return mu, S, P_sym, ld, R, upd, b_new, ch

    for it in range(1, max_iter + 1):
        max_delta = 0.0
        E_res2 = [None] * d
        for j, (mu, S, P_sym, ld, R, upd, b_new, ch) in enumerate(rmap(row, range(d))):
            st.theta_mu[j], st.theta_S[j], st.theta_P[j], st.logdet_S[j] = mu, S, P_sym, ld
            E_res2[j] = R
            st.set_h(j, upd)
            E_v[j] = st.E_v(j)
            st.psi_b[j] = b_new
            max_delta = max(max_delta, ch)
        if on_sweep is not None:
            on_sweep(it, max_delta, E_res2, E_v)
        if max_delta < tol:
            converged = True
            break
    return it, converged, max_delta


def _output(st, d, q_h_mu, q_h_var, **extra):
    return dict(
        q_theta_mu=st.theta_mu, q_theta_S=st.theta_S,
        q_nu_mu=[st.theta_mu[j][j:] for j in range(d)],
        q_nu_S=[st.theta_S[j][j:, j:] for j in range(d)],
        q_beta_mu=[st.theta_mu[j][:j] for j in range(d)],
        q_beta_S=[st.theta_S[j][:j, :j] for j in range(d)],
        q_psi_a=st.psi_a, q_psi_b=st.psi_b, q_h_mu=q_h_mu, q_h_var=q_h_var, **extra)


# ============================================================================
# SVB
# ============================================================================
def strvi_structural_hetero(y, x=None, r=1, batch_sizes=None, tau=1000., s0_sq=0.01,
                            a_psi=0.001, b_psi=0.001, max_iter=5000, tol=1e-6,
                            verbose=True, init='ols', psi_init=0.02,
                            nr_tol=1e-10, nr_max_iter=100, warn_nonconvergence=True,
                            n_jobs=1):
    """SVB for the structural-form VAR-SV

    y : (n, d), x : (n, p) or None, r : lag order(1)
    init = 'ols'   : batch 1 starts as the full-data VI; 'prior' : q = prior.
    psi_init : E[1/psi] = 1/psi_init for the Laplace start of batch 1 (init='ols').
    """
    if init not in ('ols', 'prior'):
        raise ValueError("init must be 'ols' or 'prior'.")
    y, x = _check_inputs(y, x, tau=tau, s0_sq=s0_sq, a_psi=a_psi, b_psi=b_psi, tol=tol,
                         psi_init=psi_init, nr_tol=nr_tol)
    r = int(r)
    batch_sizes = np.asarray(batch_sizes, dtype=int)
    if batch_sizes.sum() != y.shape[0]:
        raise ValueError('sum(batch_sizes) must equal nrow(y)')
    warmup()

    n, d = y.shape
    p = 0 if x is None else x.shape[1]
    K = 1 + r * (d + p)
    ends = np.cumsum(batch_sizes)
    starts = np.r_[0, ends[:-1]]
    B = len(batch_sizes)

    st = _State(d)
    for j in range(d):                                   # q^(0) = prior
        st.theta_mu[j] = np.zeros(j + K)
        st.theta_S[j] = np.eye(j + K) * tau
        st.theta_P[j] = np.eye(j + K) / tau
    st.psi_a[:], st.psi_b[:] = a_psi, b_psi
    prev_h_mu, prev_h_var = np.zeros(d), np.full(d, s0_sq)
    q_h_mu = np.full((n - r + 1, d), np.nan)
    q_h_var = np.full((n - r + 1, d), np.nan)
    n_iter = np.zeros(B, dtype=int)
    converged = np.zeros(B, dtype=bool)
    max_change = np.zeros(B)
    newton_steps = np.zeros(B, dtype=int)
    newton_fallbacks = np.zeros(B, dtype=int)
    batch_time = np.zeros(B)                            # wall-clock seconds per batch

    def on_sweep(it, max_delta, E_res2, E_v):
        if verbose and max_delta < tol:
            print(f'   -> Converged at iteration {it}| Max scaled change: {max_delta:.3e}')

    y_tail = x_tail = None
    with _row_map(n_jobs) as rmap:
        for b in range(B):
            t_batch = time.perf_counter()
            sl = slice(starts[b], ends[b])
            Zinfo = build_z(y[sl], None if x is None else x[sl], r, y_tail, x_tail)
            Z, Y = Zinfo['Z'], Zinfo['y_target']
            y_tail, x_tail = Zinfo['y_tail'], Zinfo['x_tail']
            Us = _designs(Z, Y)
            T_b = Y.shape[0]
            m0, v0 = prev_h_mu.copy(), prev_h_var.copy()   # boundary density of this block

            # current posterior -> prior (fixed within the batch)
            prec_prior = list(st.theta_P)
            eta_prior = [P @ m for P, m in zip(prec_prior, st.theta_mu)]
            prior_psi_a, prior_psi_b = st.psi_a.copy(), st.psi_b.copy()
            st.psi_a = prior_psi_a + 0.5 * T_b
            # q(psi) is updated before q(h) in every sweep, so this starting rate is
            # used only by the ols start of batch 1 and the first change measure.
            st.psi_b = st.psi_a * psi_init if (b == 0 and init == 'ols') else prior_psi_b.copy()

            # q(h) start: boundary mean, diagonal boundary variance
            for j in range(d):
                st.h_mu[j] = np.full(T_b + 1, m0[j])
                st.h_diag[j] = np.full(T_b + 1, v0[j])
                st.h_off[j] = np.zeros(T_b)
            st.newton_steps = st.newton_fallbacks = 0
            if b == 0 and init == 'ols':
                _init_ols(Z, Y, Us, tau, st, m0, v0, nr_tol, nr_max_iter, rmap)

            it, conv, ch = _cavi(Y, Us, st, prec_prior, eta_prior, prior_psi_b, m0, v0, tol,
                                 max_iter, nr_tol, nr_max_iter, rmap, on_sweep)
            n_iter[b], converged[b], max_change[b] = it, conv, ch
            newton_steps[b], newton_fallbacks[b] = st.newton_steps, st.newton_fallbacks
            if not conv and warn_nonconvergence:
                warnings.warn(f'Batch {b + 1}: maximum iterations reached (change={ch:.3g}).',
                              RuntimeWarning, stacklevel=2)

            rows = slice(ends[b] - r - T_b, ends[b] - r + 1)     # boundary + T_b new states
            for j in range(d):
                q_h_mu[rows, j] = st.h_mu[j]
                q_h_var[rows, j] = st.h_diag[j]
                prev_h_mu[j], prev_h_var[j] = st.h_mu[j][-1], st.h_diag[j][-1]
            batch_time[b] = time.perf_counter() - t_batch
            if verbose:
                print(f'[Batch {b + 1}/{B}] done (iters: {it})')

    return _output(st, d, q_h_mu, q_h_var, n_iter=n_iter, converged=converged,
                   max_change=max_change, newton_steps=newton_steps,
                   newton_fallbacks=newton_fallbacks, batch_time=batch_time)


# ============================================================================
# Full-data VI
# ============================================================================
def _elbo(st, E_res2, E_v, T, tau, a_psi, b_psi, m0, v0):
    val = 0.0
    for j in range(len(E_v)):
        a, b = st.psi_a[j], st.psi_b[j]
        einv, elog = a / b, np.log(b) - digamma(a)
        hm, hd, ho = st.h_mu[j], st.h_diag[j], st.h_off[j]
        inc = (float(np.sum(np.diff(hm) ** 2))
               + float(np.sum(nonnegative(hd[1:] + hd[:-1] - 2 * ho, 'increment variances'))))
        val += -0.5 * (T * _LOG2PI + np.sum(hm[1:] + E_v[j] * E_res2[j]))
        val += -0.5 * (T * (_LOG2PI + elog) + einv * inc)
        val += -0.5 * (_LOG2PI + np.log(v0) + (hd[0] + (hm[0] - m0) ** 2) / v0)
        mu, S = st.theta_mu[j], st.theta_S[j]
        m = mu.size
        val += -0.5 * (m * (_LOG2PI + np.log(tau)) + (mu @ mu + np.trace(S)) / tau)
        val += a_psi * np.log(b_psi) - gammaln(a_psi) - (a_psi + 1) * elog - b_psi * einv
        val += 0.5 * (m * (1 + _LOG2PI) + st.logdet_S[j])
        val += 0.5 * ((T + 1) * (1 + _LOG2PI) - st.h_logdet[j])
        val += a + np.log(b) + gammaln(a) - (a + 1) * digamma(a)
    if not np.isfinite(val):
        raise NumericalError('Nonfinite ELBO.')
    return float(val)


def vi_structural_hetero(y, x=None, r=1, tau=1000., s0_sq=0.01, a_psi=0.001, b_psi=0.001,
                         max_iter=5000, tol=1e-6, verbose=True, psi_init=0.02,
                         nr_tol=1e-10, nr_max_iter=100, warn_nonconvergence=True,
                         compute_elbo=False, n_jobs=1):
    """Full-data VI for the structural-form VAR-SV"""
    y, x = _check_inputs(y, x, tau=tau, s0_sq=s0_sq, a_psi=a_psi, b_psi=b_psi, tol=tol,
                         psi_init=psi_init, nr_tol=nr_tol)
    r = int(r)
    warmup()
    Zinfo = build_z(y, x, r)
    Z, Y = Zinfo['Z'], Zinfo['y_target']
    Us = _designs(Z, Y)
    T, d = Y.shape
    K = Z.shape[1]
    m0, v0 = np.zeros(d), np.full(d, float(s0_sq))      # h_{j,0} ~ N(0, s0^2)

    st = _State(d)
    st.psi_a[:] = a_psi + 0.5 * T
    st.psi_b[:] = st.psi_a * psi_init
    prec_prior = [np.eye(j + K) / tau for j in range(d)]
    eta_prior = [np.zeros(j + K) for j in range(d)]
    prior_psi_b = np.full(d, b_psi)
    elbo_hist = []

    def on_sweep(it, max_delta, E_res2, E_v):
        if compute_elbo:
            elbo_hist.append(_elbo(st, E_res2, E_v, T, tau, a_psi, b_psi, 0.0, float(s0_sq)))
        if verbose and (it == 1 or it % 100 == 0 or max_delta < tol):
            msg = f'   iter {it:5d}  max scaled change {max_delta:.3e}'
            print(msg + (f'  ELBO {elbo_hist[-1]:.6f}' if compute_elbo else ''))

    with _row_map(n_jobs) as rmap:
        _init_ols(Z, Y, Us, tau, st, m0, v0, nr_tol, nr_max_iter, rmap)
        it, conv, ch = _cavi(Y, Us, st, prec_prior, eta_prior, prior_psi_b, m0, v0, tol,
                             max_iter, nr_tol, nr_max_iter, rmap, on_sweep)
    if verbose:
        print(f'   -> {"Converged" if conv else "Stopped"} at iteration {it}')
    if not conv and warn_nonconvergence:
        warnings.warn(f'Maximum iterations reached (change={ch:.3g}).', RuntimeWarning, stacklevel=2)

    out = _output(st, d, np.column_stack(st.h_mu), np.column_stack(st.h_diag),
                  n_iter=it, converged=conv, max_change=ch,
                  newton_steps=st.newton_steps, newton_fallbacks=st.newton_fallbacks)
    if compute_elbo:
        out['elbo'] = np.asarray(elbo_hist)
    return out
