"""VAR-SV simulation + replication
True parameter generation: 
  Theta                  : mixture of N(0.1, 0.1^2), N(-0.1, 0.1^2), rounded to 3 digits
  L                       : unit lower triangular, [L]_{jk} ~ N(0, s^2), k < j,
                            s = 0.05 (weak) / 0.5 (strong).
  h                       : h_{j,t} = phi h_{j,t-1} + eta, eta ~ N(0, psi_j), phi = 0.99,
                            h_{j,0} ~ N(0, k0 psi_j), k0 = 1.
  psi_j                   : U(0.01, 0.05), rounded to 4 digits.
  x_t                     : iid N(0, I_p).
  y_t = c + sum_l Theta_l [y_{t-l}; x_{t-l}] + L^{-1} eps_t,  eps_{j,t} ~ N(0, exp(h_{j,t})).
"""
import argparse
import csv
import os

import numpy as np

LAG_R, P_X = 1, 2
L_SCALE = {"weak": 0.05, "strong": 0.5}


# 1. true parameters
def draw_true_params(d, p, r, rng, theta_mean=0.1, theta_sd=0.1, psi_min=0.01, psi_max=0.05,
                     k0=1.0, max_tries=1000):
    """Theta, L_raw (standard normal, k < j), psi, h0. L_true = I + L_scale * L_raw."""
    K_block = d + p
    K_total = 1 + r * K_block                       # [intercept | lag 1 (y, x) | ... | lag r]
    for n_redraw in range(max_tries):
        m = rng.choice([-1.0, 1.0], size=(d, K_total)) * theta_mean
        Th = np.round(rng.normal(m, theta_sd), 3)
        comp = np.zeros((d * r, d * r))             # companion matrix of the y-lag blocks
        comp[:d] = np.hstack([Th[:, 1 + l * K_block: 1 + l * K_block + d] for l in range(r)])
        if r > 1:
            comp[d:, :d * (r - 1)] = np.eye(d * (r - 1))
        rho = float(np.max(np.abs(np.linalg.eigvals(comp))))
        if rho < 1:
            break
    else:
        raise RuntimeError(f"No stationary Theta in {max_tries} draws")
    L_raw = np.zeros((d, d))
    L_raw[np.tril_indices(d, -1)] = rng.standard_normal(d * (d - 1) // 2)
    psi = np.round(rng.uniform(psi_min, psi_max, d), 4)
    h0 = rng.normal(0.0, np.sqrt(k0 * psi))
    return dict(d=d, p=p, r=r, Theta_stacked=Th, L_raw=L_raw, psi_true=psi, h0_true=h0,
                spectral_radius=rho, n_theta_redraw=n_redraw)


# 2. one data path
def simulate_path(par, L_true, T, x_all, rng, phi=0.99):
    """y, h for t = 1..T given the parameters; rows 0..r-1 are initial values (y = 0, h = h_0)."""
    d, p, r = par["d"], par["p"], par["r"]
    n_all = r + T
    Th = par["Theta_stacked"]
    c, K_block = Th[:, 0], d + p
    A = [Th[:, 1 + l * K_block: 1 + (l + 1) * K_block] for l in range(r)]   # lag-l block [y, x]
    h = np.empty((n_all, d))
    h[:r] = par["h0_true"]
    eta = rng.standard_normal((n_all - r, d)) * np.sqrt(par["psi_true"])
    for t in range(r, n_all):
        h[t] = phi * h[t - 1] + eta[t - r]
    eps = rng.standard_normal((n_all, d)) * np.exp(h / 2)
    u = np.linalg.solve(L_true, eps.T).T                    # reduced-form u = L^{-1} eps
    W_x = x_all                                             # x part of the regressors
    y = np.zeros((n_all, d))
    for t in range(r, n_all):
        m = c.copy()
        for l in range(r):
            m += A[l][:, :d] @ y[t - 1 - l] + A[l][:, d:] @ W_x[t - 1 - l]
        y[t] = m + u[t]
    if not np.all(np.isfinite(y)):
        raise RuntimeError("Simulated y is not finite (explosive VAR?)")
    keep = slice(r, n_all)
    return y[keep], h[keep]


# 3. write .npz file
def write_npz(path, par, L_true, T, y, h, x_all, settings, obj, overwrite):
    if os.path.exists(path) and not overwrite:
        return False
    d, p, r = par["d"], par["p"], par["r"]
    Th = par["Theta_stacked"]
    arrays = dict(c_true=Th[:, 0], Theta_stacked=Th, L_true=L_true,
                  psi_true=par["psi_true"], h0_true=par["h0_true"],
                  h_true=h, v_true=np.exp(-h),
                  call__T=np.array([float(T)]), call__d=np.array([float(d)]),
                  call__p=np.array([float(p)]), call__r=np.array([float(r)]))
    K_block = d + p
    for l in range(r):
        arrays[f"Theta_list__{l}"] = Th[:, 1 + l * K_block: 1 + (l + 1) * K_block]
    if obj == "simSV":
        arrays["x_all"] = x_all
    for k, v in settings.items():
        arrays[f"settings__{k}"] = np.atleast_1d(np.asarray(v))
    arrays.update(object=np.asarray(obj), y_obs=y, r=np.int64(r), d=np.int64(d), x_obs=x_all[r:])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return True


def generate_setting(par, x_master, T, dependence, seed, param_seed, n_rep, out_dir,
                     base_only=False, overwrite=False, phi=0.99):
    d, r = par["d"], par["r"]
    L_scale = L_SCALE[dependence]
    L_true = np.eye(d) + L_scale * par["L_raw"]
    x_all = x_master[: r + T]
    settings = dict(dependence=dependence, L_scale=L_scale, theta_mean=0.1, theta_sd=0.1,
                    psi_range=np.array([0.01, 0.05]), k0=1.0, phi=phi, warmup=0.0,
                    seed=np.int32(seed), param_seed=np.int32(param_seed),
                    spectral_radius=par["spectral_radius"], n_theta_redraw=float(par["n_theta_redraw"]))
    # base path and replicate seeds from separate streams (skipping a file keeps the others)
    base_path = os.path.join(out_dir, f"dat_d{d}_T{T}.npz")
    if overwrite or not os.path.exists(base_path):
        y, h = simulate_path(par, L_true, T, x_all, np.random.default_rng([seed, 0]), phi)
        write_npz(base_path, par, L_true, T, y, h, x_all, settings, "simSV", True)
    n_new = 0
    if not base_only:
        rep_seeds = np.random.default_rng([seed, 1]).integers(1, 10**6, size=n_rep)
        for k in range(1, n_rep + 1):
            path = os.path.join(out_dir, f"dat_d{d}_T{T}_{k}.npz")
            if os.path.exists(path) and not overwrite:
                continue
            y, h = simulate_path(par, L_true, T, x_all, np.random.default_rng(int(rep_seeds[k - 1])), phi)
            s = dict(settings, rep=np.int32(k), rep_seed=np.int32(rep_seeds[k - 1]))
            write_npz(path, par, L_true, T, y, h, x_all, s, "sim_rep", True)
            n_new += 1
    print(f"[{dependence} d={d} T={T}] spectral radius {par['spectral_radius']:.3f}, "
          f"cond(L) {np.linalg.cond(L_true):.1f}, new replicates {n_new}", flush=True)


# 4. run
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="data_v5_npz")
    ap.add_argument("--dims", type=int, nargs="+", default=[3, 10, 25])
    ap.add_argument("--T", type=int, nargs="+", default=[1000, 5000, 20000, 100000])
    ap.add_argument("--deps", nargs="+", default=["weak", "strong"], choices=["weak", "strong"])
    ap.add_argument("--n-rep", type=int, default=200)
    ap.add_argument("--master-seed", type=int, default=2026)
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    # every seed depends only on (master seed, d[, T, dependence]), so running a subset
    # of --dims / --T / --deps gives the same true values and data as the full run
    param_seeds = {d: int(np.random.default_rng([a.master_seed, d]).integers(1, 10**6)) for d in a.dims}
    grid = [(T, d, dep) for dep in a.deps for d in a.dims for T in a.T]
    seeds = [int(np.random.default_rng([a.master_seed, d, T, ["weak", "strong"].index(dep)]).integers(1, 10**6))
             for T, d, dep in grid]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "settings_seeds.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["T", "d", "dep", "seed", "param_seed"])
        for (T, d, dep), s in zip(grid, seeds):
            w.writerow([T, d, dep, int(s), param_seeds[d]])

    for d in a.dims:
        rng = np.random.default_rng(param_seeds[d])
        par = draw_true_params(d, P_X, LAG_R, rng)
        x_master = rng.standard_normal((LAG_R + max(a.T), P_X))
        np.savez_compressed(os.path.join(a.out, f"true_params_d{d}.npz"), x_master=x_master,
                            **{k: np.asarray(v) for k, v in par.items()})
        for (T, dd, dep), s in zip(grid, seeds):
            if dd == d:
                generate_setting(par, x_master, T, dep, int(s), param_seeds[d], a.n_rep,
                                 os.path.join(a.out, dep, f"T{T}", f"d{d}"),
                                 base_only=a.base_only, overwrite=a.overwrite)


if __name__ == "__main__":
    main()
