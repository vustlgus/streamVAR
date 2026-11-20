# ============================================================================
# Reduced-form VAR-SV
# ============================================================================

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.linalg.lapack import dpotri
from scipy.special import digamma, gammaln

from _kernels import laplace_core, warmup, ITER_LIMIT_MSG

__all__ = ['strvi_reduced_hetero', 'vi_reduced_hetero', 'build_z', 'update_h',
           'NumericalError', 'warmup']
_LOG2PI = float(np.log(2 * np.pi))


class NumericalError(RuntimeError):
    """A numerical failure; the statistical target is not silently altered."""


# ============================================================================
# Helpers
# ============================================================================
def build_z(y_b, x_b, r, y_tail=None, x_tail=None):
    """Lagged design Z_t = (1, z_{t-1}).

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


def _caches(Z, st, d):
    MuNu = np.column_stack([Z @ st.theta_mu[l][l:] for l in range(d)])
    VarNu = np.column_stack([nonnegative(_quad_diag(Z, st.theta_S[l][l:, l:]),
                                         'regressor variances') for l in range(d)])
    return MuNu, VarNu


def _expected_sq_res(j, Z, Y, st, E_R, VarNu, mu_nuz, var_nu):
    y_j = Y[:, j]
    if j > 0:
        mu_t, S_t = st.theta_mu[j], st.theta_S[j]
        mu_b, S_b = mu_t[:j], S_t[:j, :j]
        E_r, V_r = E_R[:, :j], VarNu[:, :j]
        mu_br = E_r @ mu_b
        var_beta = _quad_diag(E_r, S_b) + V_r @ (mu_b ** 2 + np.diag(S_b))
        cov_bn = np.einsum('ij,ij->i', E_r @ S_t[:j, j:], Z)
    else:
        mu_br = var_beta = cov_bn = 0.0
    return nonnegative((y_j - mu_br - mu_nuz) ** 2 + var_beta + var_nu + 2 * cov_bn,
                       'expected squared residuals')


def _init_ols(Z, Y, tau, st, m0, v0, nr_tol, nr_max_iter, rmap):
    """Ridge-OLS initialization for full-VI"""
    T, d = Y.shape
    K = Z.shape[1]
    fact = cho_factor(Z.T @ Z + np.eye(K) / tau, lower=True)
    res0 = Y - Z @ cho_solve(fact, Z.T @ Y)
    for j in range(d):
        s2 = max(float(np.mean(res0[:, j] ** 2)), 1e-6)
        W0 = np.hstack([res0[:, :j], Z]) if j > 0 else Z
        P0 = W0.T @ W0 / s2 + np.eye(W0.shape[1]) / tau
        st.theta_mu[j], st.theta_S[j], _, st.logdet_S[j] = gaussian_from_natural(P0, W0.T @ Y[:, j] / s2)
    MuNu, VarNu = _caches(Z, st, d)
    E_R = Y - MuNu
    R0 = [_expected_sq_res(j, Z, Y, st, E_R, VarNu, MuNu[:, j], VarNu[:, j]) for j in range(d)]

    def init_h(j):
        h0 = np.full(T + 1, np.log(max(float(np.mean(R0[j])), 1e-6)))
        h0[0] = m0[j]
        return update_h(h0, R0[j], st.psi_a[j] / st.psi_b[j], m0[j], v0[j], nr_max_iter, nr_tol)
    for j, upd in enumerate(rmap(init_h, range(d))):
        st.set_h(j, upd)


def _cavi(Z, Y, st, prec_prior, eta_prior, prior_psi_b, m0, v0, tol, max_iter,
          nr_tol, nr_max_iter, rmap, on_sweep=None):
    """Within-block CAVI"""
    T, d = Y.shape
    K = Z.shape[1]
    E_v = [st.E_v(j) for j in range(d)]
    MuNu, VarNu = _caches(Z, st, d)
    converged, max_delta, it = False, np.inf, 0
    for it in range(1, max_iter + 1):
        max_delta = 0.0
        E_res2 = [None] * d

        # ---- q(theta_j), j = 1..d (Gauss-Seidel) ----
        for j in range(d):
            E_vj, y_j = E_v[j], Y[:, j]
            E_R = Y - MuNu
            # downstream equations k > j, accumulated as weights
            w = E_vj.copy()
            u = np.zeros(T)
            for k in range(j + 1, d):
                mu_tk, S_tk = st.theta_mu[k], st.theta_S[k]
                mu_bk = mu_tk[:k]
                E_b2 = mu_bk[j] ** 2 + S_tk[j, j]
                E_bb = mu_bk[j] * mu_bk + S_tk[j, :k]
                z_bnu = mu_bk[j] * MuNu[:, k] + Z @ S_tk[k:, j]          # Z E[beta_kj nu_k]
                sum_other = E_R[:, :k] @ E_bb - E_R[:, j] * E_bb[j]     # l < k, l != j
                E_ba = Y[:, k] * mu_bk[j] - y_j * E_b2 - z_bnu - sum_other
                w += E_b2 * E_v[k]
                u += E_v[k] * E_ba
            Sum_ZZ = Z.T @ (w[:, None] * Z)
            m_nu = Z.T @ (E_vj * y_j - u)
            if j > 0:
                E_r, V_r = E_R[:, :j], VarNu[:, :j]
                vEr = E_vj[:, None] * E_r
                Sum_Err = E_r.T @ vEr
                Sum_Err[np.diag_indices(j)] += E_vj @ V_r
                Sum_rZ = vEr.T @ Z
                S_batch = np.block([[Sum_Err, Sum_rZ], [Sum_rZ.T, Sum_ZZ]])
                m_batch = np.r_[vEr.T @ y_j, m_nu]
            else:
                S_batch, m_batch = Sum_ZZ, m_nu
            mu_new, S_new, P_new, ld = gaussian_from_natural(prec_prior[j] + S_batch,
                                                             eta_prior[j] + m_batch)
            max_delta = max(max_delta, scaled_change(mu_new, st.theta_mu[j]),
                            scaled_change(S_new, st.theta_S[j]))
            st.theta_mu[j], st.theta_S[j], st.theta_P[j], st.logdet_S[j] = mu_new, S_new, P_new, ld
            MuNu[:, j] = Z @ mu_new[j:]
            VarNu[:, j] = nonnegative(_quad_diag(Z, S_new[j:, j:]), 'regressor variances')
            E_res2[j] = _expected_sq_res(j, Z, Y, st, E_R, VarNu, MuNu[:, j], VarNu[:, j])

        # ---- q(psi_j) then q(h_j) (Algorithm 1), independent across j ----
        def latent(j):
            # q(psi_j) from the current q(h_j)   (Proposition 2)
            hd0, ho0 = st.h_diag[j], st.h_off[j]
            term1 = float(np.sum(np.diff(st.h_mu[j]) ** 2))
            term2 = float(np.sum(nonnegative(hd0[1:] + hd0[:-1] - 2 * ho0, 'increment variances')))
            b_new = prior_psi_b[j] + 0.5 * (term1 + term2)
            ch_psi = abs(b_new - st.psi_b[j]) / (1 + abs(st.psi_b[j]))
            # q(h_j) with the new E[1/psi_j]     (Proposition 4, 5)
            upd = update_h(st.h_mu[j], E_res2[j], st.psi_a[j] / b_new, m0[j], v0[j],
                           nr_max_iter, nr_tol)
            ch = max(ch_psi, scaled_change(upd['mean'], st.h_mu[j]),
                     scaled_change(upd['diag'], st.h_diag[j]), scaled_change(upd['off'], st.h_off[j]))
            return upd, b_new, ch
        for j, (upd, b_new, ch) in enumerate(rmap(latent, range(d))):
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
def strvi_reduced_hetero(y, x=None, r=1, batch_sizes=None, tau=1000., s0_sq=0.01,
                         a_psi=0.001, b_psi=0.001, max_iter=5000, tol=1e-6,
                         verbose=True, init='ols', psi_init=0.02,
                         nr_tol=1e-10, nr_max_iter=100, warn_nonconvergence=True,
                         n_jobs=1):
    """SVB for the reduced-form VAR-SV
    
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

    def on_sweep(it, max_delta, E_res2, E_v):
        if verbose and max_delta < tol:
            print(f'   -> Converged at iteration {it}| Max scaled change: {max_delta:.3e}')

    y_tail = x_tail = None
    with _row_map(n_jobs) as rmap:
        for b in range(B):
            sl = slice(starts[b], ends[b])
            Zinfo = build_z(y[sl], None if x is None else x[sl], r, y_tail, x_tail)
            Z, Y = Zinfo['Z'], Zinfo['y_target']
            y_tail, x_tail = Zinfo['y_tail'], Zinfo['x_tail']
            T_b = Y.shape[0]
            m0, v0 = prev_h_mu.copy(), prev_h_var.copy()   # boundary density of current block

            # current posterior -> prior
            prec_prior = list(st.theta_P)
            eta_prior = [P @ m for P, m in zip(prec_prior, st.theta_mu)]
            prior_psi_a, prior_psi_b = st.psi_a.copy(), st.psi_b.copy()
            st.psi_a = prior_psi_a + 0.5 * T_b
            st.psi_b = st.psi_a * psi_init if (b == 0 and init == 'ols') else prior_psi_b.copy()

            # q(h) start: boundary mean, diagonal boundary variance
            for j in range(d):
                st.h_mu[j] = np.full(T_b + 1, m0[j])
                st.h_diag[j] = np.full(T_b + 1, v0[j])
                st.h_off[j] = np.zeros(T_b)
            st.newton_steps = st.newton_fallbacks = 0
            if b == 0 and init == 'ols':
                _init_ols(Z, Y, tau, st, m0, v0, nr_tol, nr_max_iter, rmap)

            it, conv, ch = _cavi(Z, Y, st, prec_prior, eta_prior, prior_psi_b, m0, v0, tol,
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
            if verbose:
                print(f'[Batch {b + 1}/{B}] done (iters: {it})')

    return _output(st, d, q_h_mu, q_h_var, n_iter=n_iter, converged=converged,
                   max_change=max_change, newton_steps=newton_steps,
                   newton_fallbacks=newton_fallbacks)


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


def vi_reduced_hetero(y, x=None, r=1, tau=1000., s0_sq=0.01, a_psi=0.001, b_psi=0.001,
                      max_iter=5000, tol=1e-6, verbose=True, psi_init=0.02,
                      nr_tol=1e-10, nr_max_iter=100, warn_nonconvergence=True,
                      compute_elbo=False, n_jobs=1):
    """Full-data VI for the reduced-form VAR-SV"""
    y, x = _check_inputs(y, x, tau=tau, s0_sq=s0_sq, a_psi=a_psi, b_psi=b_psi, tol=tol,
                         psi_init=psi_init, nr_tol=nr_tol)
    r = int(r)
    warmup()
    Zinfo = build_z(y, x, r)
    Z, Y = Zinfo['Z'], Zinfo['y_target']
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
        _init_ols(Z, Y, tau, st, m0, v0, nr_tol, nr_max_iter, rmap)
        it, conv, ch = _cavi(Z, Y, st, prec_prior, eta_prior, prior_psi_b, m0, v0, tol,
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
