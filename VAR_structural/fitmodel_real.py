## 0) Run the Model on the real data: structural-form VAR-SV, SVB or VB
import os
import sys
import time
import numpy as np
import pandas as pd

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
from structural import strvi_structural_hetero, vi_structural_hetero, warmup
from data_io import save_result   # read back with data_io.load_result

np.random.seed(42)
os.chdir(CODE_DIR)

####### Experiment Setting #######
args = sys.argv[1:]
if len(args) < 1 or args[0] not in ("stream", "vanilla"):
    sys.exit("usage: python fitmodel_real.py <stream|vanilla> [step]")
model = args[0]                 # stream(SVL) or vanilla(VI)
STEP = int(args[1]) if len(args) > 1 else 4800

DATA_NAME = "new_futures_binance_15m_3y_full"
DATA_PATH = f"data_real/{DATA_NAME}.csv"
Y_COLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT', 'BNBUSDT',
          'DOGEUSDT', 'ADAUSDT', 'DOTUSDT', 'LTCUSDT', 'LINKUSDT']
X_COLS = ["m_common", "mr_ES", "mr_ZT", "mr_GC", "mr_CL"]
R_LAG = 1
BATCH_SIZE = 480                # SVL batch: 480 x 15 min = 5 days (105,120 = 219 x 480)
VI_KWARGS = dict(r=R_LAG, tau=1000, a_psi=0.001, b_psi=0.001, max_iter=5000, tol=1e-6)

SAVE_FILENAME = f"models/{model}_py/real_{DATA_NAME}.npz"
FULL_LOG = f"time/timelog_real_{model}_py.csv"
BATCH_LOG = "time/timelog_real_stream_batches_py.csv"
WINDOW_LOG = "time/timelog_real_vanilla_windows_py.csv"
COMPARE_LOG = "time/timecompare_real_py.csv"
print(f">>> Running with arguments: model = {model}, data = {DATA_PATH}"
      + (f", window step = {STEP}" if model == "vanilla" else ""))
##################################

warmup()   # numba compilation, excluded from the timing
os.makedirs("time", exist_ok=True)


def stream_batches(n, size=BATCH_SIZE):
    """Batches of `size`; the remainder joins the first batch (one batch if n < size)."""
    k = n // size
    if k == 0:
        return [n]
    sizes = [size] * k
    sizes[0] += n - size * k
    return sizes


def window_ends(n, step):
    """Window end points step, 2*step, ..., with the full length n always included."""
    ends = list(range(step, n, step))
    if not ends or ends[-1] != n:
        ends.append(n)
    return ends


def add_meta(res, t_end):
    res["y_names"] = np.array(Y_COLS)
    res["x_names"] = np.array(X_COLS)
    res["time_start"] = np.array(str(df["open_time"].iloc[0]))
    res["time_end"] = np.array(str(df["open_time"].iloc[t_end - 1]))
    return res


def save_full(res, duration):
    save_result(SAVE_FILENAME, add_meta(res, T_len))
    np.savetxt(FULL_LOG, np.array([[1, duration]]), delimiter=",", header="Rep_ID,Duration_Sec",
               comments="", fmt=["%d", "%.6f"])


def compare_costs():
    """If both logs exist, compare the cost of updating the posterior whenever a batch arrives."""
    if not (os.path.exists(BATCH_LOG) and os.path.exists(WINDOW_LOG)):
        return
    svl = pd.read_csv(BATCH_LOG)
    vi = pd.read_csv(WINDOW_LOG).sort_values("T_end")
    if vi.empty or vi["T_end"].max() < svl["T_end"].max():
        last = int(vi["T_end"].max()) if not vi.empty else 0
        print(f"S-VI windows logged up to T = {last} of {int(svl['T_end'].max())}; "
              f"{COMPARE_LOG} will be written once all windows are done.")
        if os.path.exists(COMPARE_LOG):
            os.remove(COMPARE_LOG)                       # remove an outdated comparison
        return
    # S-VI refit time at every batch end (linear interpolation between window ends, 0 at t = 0)
    vi_refit = np.interp(svl["T_end"], np.r_[0, vi["T_end"]], np.r_[0.0, vi["Duration_Sec"]])
    out = pd.DataFrame({
        "Batch": svl["Batch"], "T_end": svl["T_end"],
        "SVL_Batch_Sec": svl["Batch_Sec"], "SVL_Cumulative_Sec": svl["Cumulative_Sec"],
        "VI_Refit_Sec": vi_refit, "VI_Cumulative_Sec": np.cumsum(vi_refit),
        "VI_Refit_Measured": svl["T_end"].isin(vi["T_end"]),
    })
    out.to_csv(COMPARE_LOG, index=False)
    last = out.iloc[-1]
    print(f"Cost of updating at every batch ({len(out)} batches): "
          f"SVL {last['SVL_Cumulative_Sec']:.1f} sec vs. S-VI {last['VI_Cumulative_Sec'] / 3600:.2f} h "
          f"(saved to {COMPARE_LOG})")


# ------------------------------------------------------------------
# 1. Data
# ------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
y_real = df[Y_COLS].to_numpy(dtype=float)
x_real = df[X_COLS].to_numpy(dtype=float)
if not (np.isfinite(y_real).all() and np.isfinite(x_real).all()):
    sys.exit("Data contain NaN / Inf.")
T_len, d_dim = y_real.shape
print(f"=== Data: T = {T_len}, d = {d_dim}, p = {x_real.shape[1]}, r = {R_LAG}, "
      f"{df['open_time'].iloc[0]} ~ {df['open_time'].iloc[-1]} ===")

# ------------------------------------------------------------------
# 2a. S-SVL: full sample, time of every batch
# ------------------------------------------------------------------
if model == "stream":
    batch_sizes = stream_batches(T_len)
    print(f"=== SVL: {len(batch_sizes)} batches (first {batch_sizes[0]}, then {BATCH_SIZE}) ===")
    start = time.perf_counter()
    res_vi = strvi_structural_hetero(y=y_real, x=x_real, batch_sizes=batch_sizes,
                                     verbose=True, **VI_KWARGS)
    duration = time.perf_counter() - start
    save_full(res_vi, duration)

    if "batch_time" in res_vi:
        bt = np.asarray(res_vi["batch_time"], dtype=float)
        pd.DataFrame({"Batch": np.arange(1, len(bt) + 1), "T_end": np.cumsum(batch_sizes),
                      "Batch_Sec": bt, "Cumulative_Sec": np.cumsum(bt)}).to_csv(BATCH_LOG, index=False)
        print(f"Per-batch time: first {bt[0]:.3f} sec, mean of the rest {bt[1:].mean():.4f} sec, "
              f"max {bt.max():.4f} sec (saved to {BATCH_LOG})")
    else:
        print("Warning: 'batch_time' not returned; use the updated structural.py to record it.")
    n_iter_info = np.atleast_1d(res_vi["n_iter"]).tolist()

# ------------------------------------------------------------------
# 2b. S-VI: refit on growing windows 1~t, t = step, 2*step, ..., T
# ------------------------------------------------------------------
if model == "vanilla":
    ends = window_ends(T_len, STEP)
    if any(t % BATCH_SIZE for t in ends[:-1]):
        print(f"Warning: step = {STEP} is not a multiple of the SVL batch size {BATCH_SIZE}.")
    done = set()
    if os.path.exists(WINDOW_LOG):
        done = set(pd.read_csv(WINDOW_LOG)["T_end"].astype(int))
    else:
        with open(WINDOW_LOG, "w") as f:
            f.write("T_end,Duration_Sec,Converged,N_iter\n")
    if T_len in done and not os.path.exists(SAVE_FILENAME):
        done.discard(T_len)                              # refit the full sample to save its result
    print(f"=== S-VI on {len(ends)} windows: {ends[0]}, {ends[1] if len(ends) > 1 else ''}"
          f"{', ...' if len(ends) > 2 else ''}, {ends[-1]} ===")

    res_vi = None
    for t_end in ends:
        if t_end in done:
            print(f"--- T_end = {t_end}: already in log, skipped")
            continue
        start = time.perf_counter()
        res = vi_structural_hetero(y=y_real[:t_end], x=x_real[:t_end],
                                   verbose=(t_end == T_len), **VI_KWARGS)
        duration = time.perf_counter() - start
        converged = bool(np.all(res["converged"]))
        n_iter = int(np.max(np.atleast_1d(res["n_iter"])))
        # save_result(f"models/vanilla_py/windows/real_{DATA_NAME}_T{t_end}.npz",
        #             add_meta(res, t_end))                # intermediate results (disabled)
        if t_end not in done:
            with open(WINDOW_LOG, "a") as f:
                f.write(f"{t_end},{duration:.6f},{int(converged)},{n_iter}\n")
        print(f"--- T_end = {t_end:>7d}: {duration:9.2f} sec, converged = {converged}, iter = {n_iter}")
        if t_end == T_len:
            res_vi = res
            save_full(res_vi, duration)

    log = pd.read_csv(WINDOW_LOG).drop_duplicates("T_end", keep="last").sort_values("T_end")
    log.to_csv(WINDOW_LOG, index=False)
    print("\nS-VI refit time by window:")
    print(log.to_string(index=False))
    if res_vi is None:
        print("Full-sample fit already done; nothing new to save.")
        compare_costs()
        sys.exit(0)
    duration = float(log.loc[log["T_end"] == T_len, "Duration_Sec"].iloc[0])
    n_iter_info = np.atleast_1d(res_vi["n_iter"]).tolist()

compare_costs()

print("\n========================================")
print(f"Model: {model} (structural)  Data: {DATA_NAME}  T = {T_len}, d = {d_dim}")
print(f"Full-sample duration: {duration:.2f} sec")
print(f"Converged: {np.all(res_vi['converged'])}  (iterations: {n_iter_info[:5]}"
      f"{' ...' if len(n_iter_info) > 5 else ''})")
print(f"Result saved to: {SAVE_FILENAME}")
print(f"Time log saved to: {FULL_LOG}")
print("========================================")
