## Evaluate VAR-SV MCMC fits against the true parameters (manuscript Sec. 5.2, 5.3)
##   usage: python evaluate.py <reduced|structural> <strong|weak> <d> <T> [root]
##          e.g. python evaluate.py structural strong 3 1000
##   root (optional) defaults to the folder of this script
##
## Inputs  : models/mcmc_{form}_py/{dep}_d{d}_T{T}_{rep}.npz   (fitmodel.py)
##           data_v4_npz/{dep}/T{T}/d{d}/dat_d{d}_T{T}_{rep}.npz (Theta_stacked, L_true, h_true, psi_true)
## Outputs : results/{form}/{dep}/T{T}_d{d}_FE.csv        one row per replication: FE of Theta, L, h, psi
##           results/{form}/{dep}/T{T}_d{d}_coverage.csv  one row per element of Theta, L, psi
##
## FE  = || posterior mean - true ||_F  (absolute, Sec. 5.2); for psi the Euclidean norm,
##       for h the T x d matrix of h_1..h_T (h_0 excluded: it has no observation).
## L   = I - B from the draws (unit lower triangular, e_t = L u_t as in the simulation code).
## 95% CI = equal-tailed (2.5%, 97.5%) quantiles of the retained draws; coverage = share of
##       replications whose CI contains the true value (Sec. 5.3). L: elements k < j only.
##       h has no coverage: its draws are not stored (only the posterior mean h_mean).
import os
import sys
import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
from data_io import load_sim_full, load_mcmc_result

args = sys.argv[1:]
if len(args) < 4:
    sys.exit("usage: python evaluate.py <reduced|structural> <strong|weak> <d> <T> [root]")
form = {"reduced": "reduced", "re": "reduced", "structural": "structural", "st": "structural"}.get(args[0].lower())
setting, d_dim, T_len = args[1], int(float(args[2])), int(float(args[3]))
if form is None or setting not in ("strong", "weak"):
    sys.exit("form must be reduced|structural and dependence strong|weak.")
os.chdir(args[4] if len(args) > 4 else CODE_DIR)

MAX_DATA_INDEX = 210
out_dir = f"results/{form}/{setting}"
os.makedirs(out_dir, exist_ok=True)
fe_path = f"{out_dir}/T{T_len}_d{d_dim}_FE.csv"
cov_path = f"{out_dir}/T{T_len}_d{d_dim}_coverage.csv"
print(f">>> Evaluating: form = {form}, dependence = {setting}, d = {d_dim}, T = {T_len}")

# ------------------------------------------------------------------
# 1. Per replication: FE of the posterior means, CI indicators
# ------------------------------------------------------------------
fe_rows, cover, width = [], {"Theta": [], "L": [], "psi": []}, {"Theta": [], "L": [], "psi": []}
truth, r = None, None
for rplc in range(1, MAX_DATA_INDEX + 1):
    fit_path = f"models/mcmc_{form}/{setting}_d{d_dim}_T{T_len}_{rplc}.npz"
    dat_path = f"data_v5_npz/{setting}/T{T_len}/d{d_dim}/dat_d{d_dim}_T{T_len}_{rplc}.npz"
    if not (os.path.exists(fit_path) and os.path.exists(dat_path)):
        continue
    fit, dat = load_mcmc_result(fit_path), load_sim_full(dat_path)
    r = int(dat["r"])
    true = {"Theta": dat["Theta_stacked"], "L": dat["L_true"], "psi": dat["psi_true"],
            "h": dat["h_true"][r:]}                               # targets t = r+1..T
    draws = {"Theta": fit["Theta"], "L": np.eye(d_dim) - fit["B"], "psi": fit["psi"]}
    if draws["Theta"].shape[1:] != true["Theta"].shape:
        raise ValueError(f"replication {rplc}: Theta shape {draws['Theta'].shape[1:]} vs {true['Theta'].shape}")
    truth = true

    est = {k: v.mean(axis=0) for k, v in draws.items()}
    est["h"] = fit["h_mean"][1:]                                  # row 0 = h_0
    fe_rows.append([rplc] + [np.linalg.norm(est[k] - true[k]) for k in ("Theta", "L", "h", "psi")])

    for k in cover:
        lo, hi = np.quantile(draws[k], [0.025, 0.975], axis=0)
        cover[k].append((lo <= true[k]) & (true[k] <= hi))
        width[k].append(hi - lo)

n_rep = len(fe_rows)
if n_rep == 0:
    sys.exit("No (fit, data) pair found.")
print(f"=== {n_rep} replications found ===")

# ------------------------------------------------------------------
# 2. FE: one csv, columns Theta, L, h, psi
# ------------------------------------------------------------------
fe = np.array(fe_rows)
np.savetxt(fe_path, fe, delimiter=",", comments="",
           header="Rep_ID,FE_Theta,FE_L,FE_h,FE_psi", fmt=["%d"] + ["%.10g"] * 4)

# ------------------------------------------------------------------
# 3. Coverage: one csv, one row per element of Theta, L (k < j), psi
# ------------------------------------------------------------------
K = truth["Theta"].shape[1]
p = (K - 1) // r - d_dim
col_names = ["const"] + [f"{v}{i}_lag{l}" for l in range(1, r + 1)
                         for v, n in (("y", d_dim), ("x", p)) for i in range(1, n + 1)]
cov = {k: np.mean(v, axis=0) for k, v in cover.items()}
wid = {k: np.mean(v, axis=0) for k, v in width.items()}

rows = []
for j in range(d_dim):
    for k in range(K):
        rows.append(("Theta", j + 1, k + 1, col_names[k], truth["Theta"][j, k], cov["Theta"][j, k], wid["Theta"][j, k]))
for j in range(1, d_dim):
    for k in range(j):
        rows.append(("L", j + 1, k + 1, f"y{k + 1}", truth["L"][j, k], cov["L"][j, k], wid["L"][j, k]))
for j in range(d_dim):
    rows.append(("psi", j + 1, "", "", truth["psi"][j], cov["psi"][j], wid["psi"][j]))
with open(cov_path, "w") as f:
    f.write("parameter,j,k,column,true_value,coverage,mean_ci_width,n_rep\n")
    for row in rows:
        f.write(",".join(str(x) if isinstance(x, (str, int)) else f"{x:.10g}" for x in row) + f",{n_rep}\n")

print("\n=== Frobenius error (mean over replications) ===")
for i, k in enumerate(("Theta", "L", "h", "psi"), start=1):
    print(f"  FE_{k:5s} {fe[:, i].mean():.4f}")
print("=== Mean coverage ===")
for k in ("Theta", "L", "psi"):
    print(f"  {k:5s} {np.mean(cov[k][np.tril_indices(d_dim, -1)] if k == 'L' else cov[k]):.3f}")
print(f"Saved: {fe_path}\n       {cov_path}")
