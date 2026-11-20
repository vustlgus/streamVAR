## 0) Run the Model (Python port of SVAR/codes/fitmodel.R, structural form)
##    usage: python fitmodel.py <model> <dependence> <d> <T>
##           model = stream (SVL) or vanilla (VI), dependence = strong or weak
##           e.g. python fitmodel.py stream weak 3 1000
import os
import sys
import time
import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
from structural import strvi_structural_hetero, vi_structural_hetero, warmup
from data_io import load_sim_data, save_result   # data: run convert_rdata_to_npz.py once

np.random.seed(42)
os.chdir(CODE_DIR)

####### Experiment Setting #######
args = sys.argv[1:]
if len(args) < 4:
    sys.exit("usage: python fitmodel.py <stream|vanilla> <strong|weak> <d> <T>")
model = args[0]                 # stream(SVL) or vanilla(VI)
setting = args[1]               # contemporaneous dependence: strong or weak
d_dim = int(float(args[2]))     # dimension of y
T_len = int(float(args[3]))     # time series length
print(f">>> Running with arguments: model = {model}, dependence = {setting}, d = {d_dim}, T = {T_len}")
##################################

if model not in ("stream", "vanilla"):
    sys.exit("model must be 'stream' or 'vanilla'.")
if setting not in ("strong", "weak"):
    sys.exit("dependence must be 'strong' or 'weak'.")

warmup()   # numba compilation, excluded from the timings

# ------------------------------------------------------------------
# 1. Settings: target success count, search range
# ------------------------------------------------------------------
TARGET_SUCCESS = 200   # target fitting number
MAX_DATA_INDEX = 210   # maximum search number

success_count = 0      # current success number
failed_replications = []

# ------------------------------------------------------------------
# 2. Logging and save settings
# ------------------------------------------------------------------
time_log_path = f"time/timelog_{model}_{setting}_d{d_dim}_T{T_len}_py.csv"

if os.path.exists(time_log_path):
    time_matrix = np.loadtxt(time_log_path, delimiter=",", skiprows=1, ndmin=2)
    print(f"=== 기존 타임로그 파일을 로드했습니다: {time_log_path} ===")
else:
    time_matrix = np.zeros((0, 2))


def save_time_log():
    os.makedirs(os.path.dirname(time_log_path), exist_ok=True)
    np.savetxt(time_log_path, time_matrix, delimiter=",", header="Rep_ID,Duration_Sec",
               comments="", fmt=["%d", "%.6f"])


def stream_batches(n, size=500):
    """Batches of `size`; the remainder joins the first batch (one batch if n < size)."""
    k = n // size
    if k == 0:
        return [n]
    sizes = [size] * k
    sizes[0] += n - size * k
    return sizes


print(f"=== Start Replication Fitting (Target: {TARGET_SUCCESS} successes) ===")
print(f"=== Configured: dependence = {setting}, d = {d_dim}, T = {T_len} ===")
print(f"=== Time log will be saved to: {time_log_path} ===")

# ------------------------------------------------------------------
# 3. Model fitting loop
# ------------------------------------------------------------------
for rplc in range(1, MAX_DATA_INDEX + 1):

    if success_count >= TARGET_SUCCESS:
        print(f"\n>>> Target reached! ({success_count} successes). Stopping loop.")
        break

    T_str = str(T_len)
    file_path = f"data_v5_npz/{setting}/T{T_str}/d{d_dim}/dat_d{d_dim}_T{T_str}_{rplc}.npz"
    if not os.path.exists(file_path):
        continue   # Data file not found

    try:
        sim_rep = load_sim_data(file_path)

        y_sim = sim_rep["y_obs"]
        x_sim = sim_rep["x_obs"]
        r = sim_rep["r"]
        if d_dim != sim_rep["d"] or T_len != y_sim.shape[0]:
            raise ValueError("Incorrect data dimension")

        print(f"\n[Data {rplc} | d={d_dim}, T={T_len} | Progress: {success_count + 1}/{TARGET_SUCCESS}] "
              "Starting model fitting...")

        start = time.perf_counter()

        if model == "vanilla":
            res_vi = vi_structural_hetero(y=y_sim, x=x_sim, r=r, tau=1000, a_psi=0.001, b_psi=0.001,
                                          max_iter=5000, tol=1e-6, verbose=True)
        if model == "stream":
            res_vi = strvi_structural_hetero(y=y_sim, x=x_sim, r=r,
                                             batch_sizes=stream_batches(y_sim.shape[0]),
                                             tau=1000, a_psi=0.001, b_psi=0.001,
                                             max_iter=5000, tol=1e-6, verbose=True)

        duration = time.perf_counter() - start

        save_dir = f"models/{model}_py/"
        save_filename = f"{save_dir}{setting}_d{d_dim}_T{T_len}_{rplc}.npz"
        save_result(save_filename, res_vi)      # read back with data_io.load_result

        time_matrix = np.vstack([time_matrix, [rplc, duration]])
        save_time_log()

        success_count += 1
        print(f" -> Success! ({duration:.2f} sec) (Total: {success_count})")

    except Exception as e:
        print(f"\n!!! Error in replication {rplc}: {e}", file=sys.stderr)
        print("!!! Skipping this replication...", file=sys.stderr)
        failed_replications.append(rplc)

print("\n========================================")
print(f"Final Status: {success_count} successes out of {TARGET_SUCCESS} target.")
print(f"Model: {model} Dependence: {setting} Config used: d={d_dim}, T={T_len}")
print(f"Time log saved to: {time_log_path}")

if failed_replications:
    print("Warning: The following replications failed due to model errors:")
    print(", ".join(map(str, failed_replications)))
print("========================================")
