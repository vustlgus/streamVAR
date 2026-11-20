"""npz input/output for R-SVL / S-SVL (no pickle; everything read with allow_pickle=False).

Data   : one .npz per replication. Required keys used by the fitting code:
           y_obs (n, d), r, d, and x_obs (n, p) if present (missing key = NULL).
         Files written by convert_rdata_to_npz.py also keep every other field of
         the R object, flattened with '__' (e.g. L_true, h_true, Theta_list__0,
         call__T, settings__seed); `object` holds the R object name.
Result : the dict returned by the fitting functions in one .npz; per-equation
         lists are stored as name__0, name__1, ...
The original .RData files are read by load_sim_rep / load_rdata_object
(needs the `rdata` package; used by convert_rdata_to_npz.py only).
"""
import os
import numpy as np

_LIST_KEYS = ('q_theta_mu', 'q_theta_S', 'q_nu_mu', 'q_nu_S', 'q_beta_mu', 'q_beta_S')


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


# ---------------------------------------------------------------- results (.npz)
def save_result(path, res):
    arrays = {}
    for key, val in res.items():
        if key in _LIST_KEYS:
            for j, a in enumerate(val):
                arrays[f'{key}__{j}'] = np.asarray(a, dtype=float)
        else:
            arrays[key] = np.asarray(val)
    arrays['d'] = np.int64(len(res['q_theta_mu']))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_result(path):
    with np.load(path, allow_pickle=False) as f:
        d = int(f['d'])
        res = {key: [f[f'{key}__{j}'].copy() for j in range(d)] for key in _LIST_KEYS}
        for key in f.files:
            if '__' not in key and key != 'd':
                res[key] = f[key].copy()
    return res


# ---------------------------------------------------------------- .RData (conversion only)
def _converter():
    from rdata import parser, conversion

    class _Converter(conversion.SimpleConverter):
        """Convert R call objects (e.g. match.call()) to a dict of named arguments."""
        def _convert_next(self, obj):
            if getattr(getattr(obj, "info", None), "type", None) == parser.RObjectType.LANG:
                out, node = {}, obj
                while node is not None and getattr(node, "info", None) is not None and \
                        node.info.type in (parser.RObjectType.LANG, parser.RObjectType.LIST):
                    if node.tag is not None:
                        out[str(self._convert_next(node.tag))] = self._convert_next(node.value[0])
                    node = node.value[1]
                return out
            return super()._convert_next(obj)
    return parser, _Converter


def load_rdata_object(path, name=None):
    """(object name, converted object) of an .RData file; the only object if name is None."""
    parser, Converter = _converter()
    objs = Converter().convert(parser.parse_file(path))
    if name is None:
        if len(objs) != 1:
            raise ValueError(f'{path}: expected one object, found {list(objs)}')
        name = next(iter(objs))
    return str(name), objs[name]


def flatten(obj, prefix=''):
    """Nested R list -> flat {key: numpy array}; lists get __0, __1, ...; NULL is dropped."""
    out = {}
    if obj is None:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f'{prefix}__{k}' if prefix else str(k)))
        return out
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(flatten(v, f'{prefix}__{i}'))
        return out
    a = np.asarray(obj)
    if a.dtype == object:
        a = a.astype(str)
    out[prefix] = a
    return out


def _scalar_int(v):
    try:
        return int(np.asarray(v, dtype=float).ravel()[0])
    except (TypeError, ValueError, IndexError):
        return None


def _matrix(v):
    if v is None:
        return None
    a = np.asarray(v, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    return None if a.size == 0 else a


def load_sim_rep(path, name=None):
    """y_obs, x_obs, r, d (+ the full object) from an .RData simulation file."""
    oname, obj = load_rdata_object(path, name)
    call = {str(k): v for k, v in dict(obj.get("call") or {}).items()}
    y = _matrix(obj["y_obs"])
    r = _scalar_int(call.get("r"))
    if r is None:
        raise ValueError("call$r could not be read")
    d = _scalar_int(call.get("d"))
    return dict(y_obs=y, x_obs=_matrix(obj.get("x_obs")), r=r,
                d=y.shape[1] if d is None else d, object=oname, full=obj)
