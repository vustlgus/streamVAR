## Evaluate reduced-form VI / SVL fits against the true parameters (manuscript Sec. 5.2, 5.3)
##   usage: python evaluate.py <stream|vanilla> <strong|weak> <d> <T> [root]
##          e.g. python evaluate.py stream strong 3 1000
##   root (optional) defaults to the folder of this script
##
## Inputs  : models/{model}_py/{dep}_d{d}_T{T}_{rep}.npz           (fitmodel_r.py)
##           data_v4_npz/{dep}/T{T}/d{d}/dat_d{d}_T{T}_{rep}.npz (Theta_stacked, L_true, h_true, psi_true)
## Outputs : results/{model}/{dep}/T{T}_d{d}_FE.csv        one row per replication: FE of Theta, L, h, psi
##           results/{model}/{dep}/T{T}_d{d}_coverage.csv  one row per element of Theta, L, psi
##
## Final variational posterior (reduced form, theta_j = (beta_j, nu_j)):
##   Theta[j, :]  = nu_j                 ~ N(q_nu_mu[j], q_nu_S[j])
##   L[j, k]      = -beta_{j,k}  (k < j) ~ N(-q_beta_mu[j][k], q_beta_S[j][k, k])   (manuscript Sec. 2)
##   psi_j                               ~ IG(q_psi_a[j], q_psi_b[j]),  mean b / (a - 1)
##   h                                   : q_h_mu (row 0 = h_0)
## FE  = || posterior mean - true ||_F  (absolute, Sec. 5.2); for psi the Euclidean norm,
##       for h the T x d matrix of h_1..h_T (h_0 excluded: it has no observation).
## 95% CI from the marginal of the final q: Gaussian mean -/+ z_{0.975} sd for Theta and L,
##       IG 2.5% / 97.5% quantiles for psi; coverage = share of replications whose CI contains
##       the true value (Sec. 5.3). L: elements k < j only. h: no coverage (only its mean is compared).
import os
import sys
import numpy as np
from scipy.stats import invgamma, norm

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
from data_io import load_sim_full, load_result

args = sys.argv[1:]
if len(args) < 4:
    sys.exit("usage: python evaluate.py <stream|vanilla> <strong|weak> <d> <T> [root]")
model, setting, d_dim, T_len = args[0], args[1], int(float(args[2])), int(float(args[3]))
if model not in ("stream", "vanilla") or setting not in ("strong", "weak"):
    sys.exit("model must be stream|vanilla and dependence strong|weak.")
os.chdir(args[4] if len(args) > 4 else CODE_DIR)

MAX_DATA_INDEX = 210
Z975 = norm.ppf(0.975)
out_dir = f"results/{model}/{setting}"
os.makedirs(out_dir, exist_ok=True)
fe_path = f"{out_dir}/T{T_len}_d{d_dim}_FE.csv"
cov_path = f"{out_dir}/T{T_len}_d{d_dim}_coverage.csv"
print(f">>> Evaluating: model = {model} (reduced), dependence = {setting}, d = {d_dim}, T = {T_len}")

# ------------------------------------------------------------------
# 1. Per replication: FE of the variational means, CI indicators
# ------------------------------------------------------------------
fe_rows, cover, width = [], {"Theta": [], "L": [], "psi": []}, {"Theta": [], "L": [], "psi": []}
truth, r = None, None
for rplc in range(1, MAX_DATA_INDEX + 1):
    fit_path = f"models/{model}_py/{setting}_d{d_dim}_T{T_len}_{rplc}.npz"
    dat_path = f"data_v5_npz/{setting}/T{T_len}/d{d_dim}/dat_d{d_dim}_T{T_len}_{rplc}.npz"
    if not (os.path.exists(fit_path) and os.path.exists(dat_path)):
        continue
    fit, dat = load_result(fit_path), load_sim_full(dat_path)
    r = int(dat["r"])
    true = {"Theta": dat["Theta_stacked"], "L": dat["L_true"], "psi": dat["psi_true"],
            "h": dat["h_true"][r:]}                               # targets t = r+1..T

    # posterior means and marginal sds of the final q
    mean = {"Theta": np.vstack(fit["q_nu_mu"]), "L": np.eye(d_dim)}
    sd = {"Theta": np.vstack([np.sqrt(np.diag(S)) for S in fit["q_nu_S"]]), "L": np.zeros((d_dim, d_dim))}
    if mean["Theta"].shape != true["Theta"].shape:
        raise ValueError(f"replication {rplc}: Theta shape {mean['Theta'].shape} vs {true['Theta'].shape}")
    for j in range(1, d_dim):
        mean["L"][j, :j] = -fit["q_beta_mu"][j]
        sd["L"][j, :j] = np.sqrt(np.diag(fit["q_beta_S"][j]))
    a, b = fit["q_psi_a"], fit["q_psi_b"]
    mean["psi"] = b / (a - 1)
    mean["h"] = fit["q_h_mu"][1:]                                 # row 0 = h_0
    truth = true
    fe_rows.append([rplc] + [np.linalg.norm(mean[k] - true[k]) for k in ("Theta", "L", "h", "psi")])

    ci = {k: (mean[k] - Z975 * sd[k], mean[k] + Z975 * sd[k]) for k in ("Theta", "L")}
    ci["psi"] = (invgamma.ppf(0.025, a, scale=b), invgamma.ppf(0.975, a, scale=b))
    for k, (lo, hi) in ci.items():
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
# 3. Coverage rate: one csv, one row per element of Theta, L (k < j), psi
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
print("=== Mean coverage rate ===")
for k in ("Theta", "L", "psi"):
    print(f"  {k:5s} {np.mean(cov[k][np.tril_indices(d_dim, -1)] if k == 'L' else cov[k]):.3f}")
print(f"Saved: {fe_path}\n       {cov_path}")
