## 0) Run the Model: VAR-SV MCMC (same data / result layout as R-SVL, S-SVL)
##    usage: python fitmodel.py <form> <dependence> <d> <T>
##           form = reduced (Re) or structural (St), dependence = strong or weak
##           e.g. python fitmodel.py reduced weak 3 1000
import os
import sys
import time
import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "optimized"))
import varsv_mcmc as m
from data_io import load_sim_data, save_mcmc_result   # data: convert_rdata_to_npz.py of R-SVL / S-SVL

np.random.seed(42)

####### Experiment Setting #######
args = sys.argv[1:]
if len(args) < 4:
    sys.exit("usage: python fitmodel.py <reduced|structural> <strong|weak> <d> <T>")
form = {"reduced": "Re", "re": "Re", "structural": "St", "st": "St"}.get(args[0].lower())
setting = args[1]               # contemporaneous dependence: strong or weak
d_dim = int(float(args[2]))     # dimension of y
T_len = int(float(args[3]))     # time series length
if form is None:
    sys.exit("form must be 'reduced' or 'structural'.")
if setting not in ("strong", "weak"):
    sys.exit("dependence must be 'strong' or 'weak'.")
model = "mcmc"
print(f">>> Running with arguments: model = {model}, form = {form}, dependence = {setting}, d = {d_dim}, T = {T_len}")

WARMUP, DRAWS = 500, 2500      # manuscript Sec. 5.1: 3000 iterations, 500 burn-in
##################################

os.chdir(CODE_DIR)
form_name = "reduced" if form == "Re" else "structural"
data_root, model_dir, time_dir = "data_v5_npz", f"models/{model}_{form_name}/", "time"

m.warmup_compiler()   # numba compilation, excluded from the timings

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
time_log_path = f"{time_dir}/timelog_{model}_{form_name}_{setting}_d{d_dim}_T{T_len}_py.csv"

if os.path.exists(time_log_path):
    time_matrix = np.loadtxt(time_log_path, delimiter=",", skiprows=1, ndmin=2)
    print(f"=== 기존 타임로그 파일을 로드했습니다: {time_log_path} ===")
else:
    time_matrix = np.zeros((0, 2))


def save_time_log():
    os.makedirs(os.path.dirname(time_log_path), exist_ok=True)
    np.savetxt(time_log_path, time_matrix, delimiter=",", header="Rep_ID,Duration_Sec",
               comments="", fmt=["%d", "%.6f"])


print(f"=== Start Replication Fitting (Target: {TARGET_SUCCESS} successes) ===")
print(f"=== Configured: form = {form}, dependence = {setting}, d = {d_dim}, T = {T_len}, warmup = {WARMUP}, draws = {DRAWS} ===")
print(f"=== Time log will be saved to: {time_log_path} ===")

# ------------------------------------------------------------------
# 3. Model fitting loop
# ------------------------------------------------------------------
for rplc in range(1, MAX_DATA_INDEX + 1):

    if success_count >= TARGET_SUCCESS:
        print(f"\n>>> Target reached! ({success_count} successes). Stopping loop.")
        break

    T_str = str(T_len)
    file_path = f"{data_root}/{setting}/T{T_str}/d{d_dim}/dat_d{d_dim}_T{T_str}_{rplc}.npz"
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
        res = m.fit_mcmc(y_sim, x_sim, r, form=form, warmup=WARMUP, draws=DRAWS, seed=rplc)
        duration = time.perf_counter() - start

        save_filename = f"{model_dir}{setting}_d{d_dim}_T{T_len}_{rplc}.npz"
        save_mcmc_result(save_filename, res)      # read back with data_io.load_mcmc_result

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
print(f"Model: {model} ({form}) Dependence: {setting} Config used: d={d_dim}, T={T_len}")
print(f"Time log saved to: {time_log_path}")

if failed_replications:
    print("Warning: The following replications failed due to model errors:")
    print(", ".join(map(str, failed_replications)))
print("========================================")
