"""npz input/output for VAR-SV MCMC, same data format as R-SVL / S-SVL (no pickle;
everything read with allow_pickle=False).

Data   : one .npz per replication. Required keys used by the fitting code:
           y_obs (n, d), r, d, and x_obs (n, p) if present (missing key = NULL).
         Files written by convert_rdata_to_npz.py also keep every other field of
         the R object, flattened with '__' (e.g. L_true, h_true, Theta_list__0,
         call__T, settings__seed); `object` holds the R object name.
Result : one .npz per fit (save_mcmc_result): retained draws of Theta,
         Theta_tilde, B, psi, log_posterior, h_likelihood_evaluations;
         h_mean = posterior mean of h over all retained draws, computed
         successively inside sample() (same layout as q_h_mu of VI, row 0 = h_0);
         the restart state last_state__B/C/h/psi and metadata_json (incl. RNG
         state). h draws are saved only if sample(..., store_h_draws=True).
.RData -> .npz conversion: use convert_rdata_to_npz.py of R-SVL / S-SVL.
"""
import json
import os
import numpy as np

# ---------------------------------------------------------------- data (.npz)
def save_sim_data(path, y_obs, r, d=None, x_obs=None, extra=None):
    """Write a data .npz. `extra`: further flat {key: array} entries (true values etc.)."""
    y_obs = np.asarray(y_obs, dtype=float)
    arrays = dict(extra or {})
    arrays.update(y_obs=y_obs, r=np.int64(r), d=np.int64(y_obs.shape[1] if d is None else d))
    if x_obs is not None:
        arrays['x_obs'] = np.asarray(x_obs, dtype=float)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_sim_data(path):
    """y_obs, x_obs (None if absent), r, d."""
    with np.load(path, allow_pickle=False) as f:
        return dict(y_obs=f['y_obs'].copy(),
                    x_obs=f['x_obs'].copy() if 'x_obs' in f.files else None,
                    r=int(f['r']), d=int(f['d']))


def load_sim_full(path):
    """Every key of a data .npz (true parameters, settings, ...) as a flat dict."""
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


# ---------------------------------------------------------------- MCMC results (.npz)
def save_mcmc_result(path, result):
    """MCMCResult -> one .npz (h draws are included only if they were kept by sample())."""
    arrays = {k: np.asarray(v) for k, v in result.draws.items()}
    for k, v in result.last_state.items():
        arrays[f'last_state__{k}'] = np.asarray(v)
    arrays['metadata_json'] = np.asarray(json.dumps(result.metadata, default=str))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_mcmc_result(path):
    """Dict of arrays; 'last_state' (B, C, h, psi, rng_state) and 'metadata' as dicts."""
    with np.load(path, allow_pickle=False) as f:
        out = {k: f[k].copy() for k in f.files if not k.startswith('last_state__') and k != 'metadata_json'}
        last = {k[len('last_state__'):]: f[k].copy() for k in f.files if k.startswith('last_state__')}
        meta = json.loads(str(f['metadata_json']))
    if 'rng_state' in meta:
        last['rng_state'] = meta['rng_state']   # initial=out['last_state'] resumes the chain
    out['last_state'] = last
    out['metadata'] = meta
    return out
