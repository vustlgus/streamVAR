# ============================================================================
# MCMC for VAR-SV
# ============================================================================

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter
import hashlib, json, platform, os, tempfile, zipfile
import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dpotrf
import optimized_kernels as kernels

__version__ = '0.7.0-joint-row-no-interweave'

@dataclass(frozen=True)
class Priors:
    tau: float = 1000.0
    a_psi: float = 0.001
    b_psi: float = 0.001
    h0_mean: float = 0.0
    h0_var: float = 0.01

    def validate(self):
        for key in ('tau','a_psi','b_psi','h0_var'):
            x = getattr(self,key)
            if not np.isfinite(x) or x <= 0: raise ValueError(key+' must be positive and finite')
        if not np.isfinite(self.h0_mean): raise ValueError('h0_mean must be finite')


def _form(form):
    aliases = {'st':'St','structural':'St','svi':'St', 're':'Re','reduced':'Re','rvi':'Re'}
    try: return aliases[form.lower()]
    except (KeyError,AttributeError): raise ValueError('form must be St or Re') from None


def gaussian_draw(P, b, rng):
    C,info=dpotrf(np.array(P,order='F',copy=True),lower=1,clean=0,overwrite_a=1)
    if info:raise np.linalg.LinAlgError('Coefficient precision Cholesky failed: '+str(info))
    return kernels.gaussian_from_cholesky(C,np.asarray(b),rng.standard_normal(b.size))


def weighted_gram(U,w):
    A=np.asfortranarray(U*np.sqrt(w)[:,None])
    return dsyrk(1.,A,trans=1,lower=1)


class CrossProducts:
    def __init__(self,Y,Z):
        X=np.column_stack((Y,Z));self.p=X.shape[1]
        self.ii,self.jj=np.tril_indices(self.p)
        # Extreme-scale designs use the stable weighted-design fallback.
        nonzero=np.abs(X[X!=0.])
        self.enabled=(not len(nonzero) or (nonzero.min()>1e-140 and nonzero.max()<1e140)) and 8*len(X)*len(self.ii)<=128*1024**2
        self.products=None
        if self.enabled:
            self.products=np.ascontiguousarray((X[:,self.ii]*X[:,self.jj]).T)
            self.workspace=np.empty((Y.shape[1],self.p,self.p))
    def evaluate(self,weights):
        return kernels.unpack_cross_transposed(weights.T@self.products.T,self.ii,self.jj,self.workspace)


def coefficient_draw(P,b,rng):
    C,info=dpotrf(P,lower=1,clean=0,overwrite_a=1)
    if info:raise np.linalg.LinAlgError('Coefficient precision Cholesky failed: '+str(info))
    return kernels.gaussian_from_cholesky(C,b,rng.standard_normal(len(b)))


def reduced_cached_parameters(Y,Z,B,R,E,weights,tau,j,gram=weighted_gram):
    K=Z.shape[1];wj=weights[:,j];rhs=wj*Y[:,j]
    if j+1<Y.shape[1]:
        q,u=kernels.downstream_vectors(weights,E,B,Y[:,j]-R[:,j],j)
    else:q=np.zeros(len(Y));u=np.zeros(len(Y))
    P=np.empty((j+K,j+K),order='F');b=np.empty(j+K)
    P[j:,j:]=gram(Z,wj+q)
    b[j:]=Z.T@(rhs-u)
    if j:
        Rj=R[:,:j]
        P[:j,:j]=gram(Rj,wj)
        P[j:,:j]=Z.T@(wj[:,None]*Rj)
        b[:j]=Rj.T@rhs
    P.flat[::len(P)+1]+=1./tau
    return P,b



def structural_parameters(Y, U, h, tau):
    w = np.exp(-h)
    return U.T @ (w[:,None]*U) + np.eye(U.shape[1])/tau, U.T @ (w*Y)


def reduced_row_parameters(Y, Z, B, Theta, h, tau, j):
    """Exact joint full conditional for (B[j,:j],Theta[j,:]).
    """
    T,d = Y.shape; K = Z.shape[1]
    R = Y - Z @ Theta.T
    W = np.column_stack((R[:,:j],Z))
    wj = np.exp(-h[:,j])
    P = W.T @ (wj[:,None]*W) + np.eye(j+K)/tau
    b = W.T @ (wj*Y[:,j])
    if j+1 < d:
        beta = B[j+1:,j]
        wk = np.exp(-h[:,j+1:])
        E = R @ (np.eye(d)-B).T
        a = E[:,j+1:] - (Z @ Theta[j])[:,None]*beta[None,:]
        P[j:,j:] += Z.T @ ((wk @ (beta*beta))[:,None]*Z)
        b[j:] -= Z.T @ ((wk*a) @ beta)
    return P,b


def log_observation(h, residual):
    h1 = np.asarray(h)[1:]
    if not np.isfinite(h1).all(): return -np.inf
    residual = np.asarray(residual)
    nz = residual != 0
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        terms = 2*np.log(np.abs(residual[nz])) - h1[nz]
        penalty = np.sum(np.exp(terms))
    v = -0.5*(np.sum(h1)+penalty)
    return float(v) if np.isfinite(v) else -np.inf


def rw_prior_draw(T, psi, priors, rng):
    h = np.empty(T+1)
    h[0] = np.sqrt(priors.h0_var)*rng.standard_normal()
    h[1:] = h[0] + np.cumsum(np.sqrt(psi)*rng.standard_normal(T))
    return h # zero-mean prior innovation, mean is added by caller


def rw_bridge(mean_left, mean_right, n, psi, rng):
    if mean_right is None:
        return np.full(n,mean_left),np.cumsum(np.sqrt(psi)*rng.standard_normal(n))
    frac=np.arange(1,n+1)/(n+1)
    walk=np.cumsum(np.sqrt(psi)*rng.standard_normal(n+1))
    return mean_left+(mean_right-mean_left)*frac,walk[:-1]-frac*walk[-1]


def psi_conditional(h, priors):
    return priors.a_psi+(len(h)-1)/2, priors.b_psi+0.5*np.sum(np.diff(h)**2)


# Public state kernels and the fused sweep use the same exact updates.
elliptical_h=kernels.elliptical_h
elliptical_h_blocks=kernels.elliptical_h_blocks


def log_posterior(Y,Z,B,C,h,psi,priors,form):
    L = np.eye(Y.shape[1])-B
    E = Y @ L.T - Z @ C.T if _form(form)=='St' else (Y-Z @ C.T) @ L.T
    out = -0.5*(np.sum(C*C)+np.sum(B*B))/priors.tau
    out -= 0.5*np.sum((h[0]-priors.h0_mean)**2)/priors.h0_var
    for j in range(Y.shape[1]):
        a,b = psi_conditional(h[:,j],priors)
        out += log_observation(h[:,j],E[:,j])-(a+1)*np.log(psi[j])-b/psi[j]
    return float(out)


def atomic_npz(path, *, compression_level=0, **arrays):
    path=Path(path)
    if not isinstance(compression_level,int) or not 0<=compression_level<=9:
        raise ValueError('compression_level must be an integer from 0 to 9')
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.partial',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            compression=zipfile.ZIP_STORED if compression_level==0 else zipfile.ZIP_DEFLATED
            with zipfile.ZipFile(f,'w',compression=compression,compresslevel=compression_level or None,allowZip64=True) as z:
                for name,value in arrays.items():
                    with z.open(name+'.npy','w',force_zip64=True) as member:
                        np.lib.format.write_array(member,np.asanyarray(value),allow_pickle=False)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


@dataclass
class MCMCResult:
    draws: dict
    metadata: dict
    last_state: dict

    def save(self,directory,*,compression_level=0):
        p=Path(directory); p.mkdir(parents=True,exist_ok=True)
        for name in ('draws.npz','metadata.json','last_state.npz'):
            if (p/name).exists(): raise FileExistsError(p/name)
        atomic_npz(p/'draws.npz',compression_level=compression_level,**self.draws)
        atomic_npz(p/'last_state.npz',compression_level=compression_level,**self.last_state)
        (p/'metadata.json').write_text(json.dumps(self.metadata,indent=2,ensure_ascii=False))
        return p


def sample(Y,Z,*,form='St',priors=None,warmup=2000,draws=4000,thin=1,seed=20260930,
           h_steps=1,h_block_size=32,initial=None,initial_psi=0.01,progress=None,
           h_store_every=1,store_h_draws=False):
    """One MCMC chain
    """
    form=_form(form); priors=Priors() if priors is None else priors; priors.validate()
    Y=np.asarray(Y,dtype=float); Z=np.asarray(Z,dtype=float)
    if Y.ndim!=2 or Z.ndim!=2 or Y.shape[0]!=Z.shape[0] or min(Y.shape+Z.shape)<1:
        raise ValueError('Y(T,d) and Z(T,K) must be aligned nonempty matrices')
    if not np.isfinite(Y).all() or not np.isfinite(Z).all(): raise ValueError('Nonfinite data')
    for k,v in dict(warmup=warmup,draws=draws,thin=thin,h_steps=h_steps).items():
        if isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v < (0 if k=='warmup' else 1):
            raise ValueError(k+' has an invalid value')
    if not isinstance(h_block_size,(int,np.integer)) or h_block_size<0: raise ValueError('h_block_size must be a nonnegative integer')
    if not isinstance(h_store_every,(int,np.integer)) or h_store_every<1: raise ValueError('h_store_every must be positive integer')
    T,d=Y.shape; K=Z.shape[1]; rng=np.random.default_rng(seed)
    if initial is None:
        C = np.linalg.lstsq(Z,Y,rcond=None)[0].T + rng.normal(0,.02,(d,K))
        B = np.tril(rng.normal(0,.02,(d,d)),-1)
        if form=='St': C = (np.eye(d)-B) @ C
        psi = np.full(d,float(initial_psi))
        if not np.isfinite(psi).all() or np.any(psi<=0): raise ValueError('Invalid initial_psi')
        h = np.full((T+1,d),priors.h0_mean)
        h[0] += np.sqrt(priors.h0_var)*rng.standard_normal(d)
        h[1:] += rng.normal(0,.1,(T,d))
    else:
        B=np.array(initial['B'],dtype=float,copy=True); C=np.array(initial['C'],dtype=float,copy=True)
        h=np.array(initial['h'],dtype=float,copy=True); psi=np.array(initial['psi'],dtype=float,copy=True)
        if B.shape!=(d,d) or C.shape!=(d,K) or h.shape!=(T+1,d) or psi.shape!=(d,):
            raise ValueError('Initial-state shape mismatch')
        if np.any(np.triu(B)!=0) or np.any(psi<=0): raise ValueError('Invalid initial state')
        if not all(np.isfinite(a).all() for a in (B,C,h,psi)): raise ValueError('Nonfinite initial state')
        if 'rng_state' in initial: rng.bit_generator.state=initial['rng_state']
    # Equation-wise state accesses and BLAS design columns are contiguous.
    h=np.asfortranarray(h);Y=np.asfortranarray(Y);Z=np.asfortranarray(Z)
    U = [np.asfortranarray(np.column_stack((Y[:,:j],Z))) for j in range(d)] if form=='St' else []
    eye_d=np.eye(d);prior_precision=1./priors.tau
    cross_workspace=CrossProducts(Y,Z)
    log_squared_workspace=np.empty((T,d),order='F')
    out = dict(Theta=np.empty((draws,d,K)),Theta_tilde=np.empty((draws,d,K)),
               B=np.empty((draws,d,d)),h_mean=np.zeros((T+1,d)),psi=np.empty((draws,d)),
               log_posterior=np.empty(draws),h_likelihood_evaluations=np.empty((draws,d),dtype=np.int32))
    if store_h_draws: out['h']=np.empty((draws//h_store_every,T+1,d))
    total=warmup+draws*thin; evalsum=np.zeros(d,dtype=np.int64); saved=0
    t0=perf_counter(); warmup_seconds=0.;coefficient_fallbacks=0
    for it in range(total):
        weights=np.exp(-h[1:])
        cross=cross_workspace.evaluate(weights) if cross_workspace.enabled else None
        if cross is None and form=='Re':
            R=np.asfortranarray(Y-Z @ C.T)
            E=np.asfortranarray(R @ (eye_d-B).T)
        # Joint row draws of (B[j,:j], C[j]), j=1..d.
        if cross is not None:
            j=kernels.coefficient_sweep(cross,B,C,priors.tau,rng,form=='St')
            while j<d:
                coefficient_fallbacks+=1
                if form=='St':P,b=structural_parameters(Y[:,j],U[j],h[1:,j],priors.tau)
                else:P,b=reduced_row_parameters(Y,Z,B,C,h[1:],priors.tau,j)
                v=coefficient_draw(np.asfortranarray(P),b,rng)
                B[j,:j]=v[:j];C[j]=v[j:]
                j=kernels.coefficient_sweep(cross,B,C,priors.tau,rng,form=='St',j+1)
        else:
            for j in range(d):
                if form=='St':
                    P=weighted_gram(U[j],weights[:,j]);P.flat[::len(P)+1]+=prior_precision
                    b=U[j].T @ (weights[:,j]*Y[:,j])
                else:P,b=reduced_cached_parameters(Y,Z,B,R,E,weights,priors.tau,j)
                v=coefficient_draw(P,b,rng)
                B[j,:j]=v[:j];C[j]=v[j:]
                if form=='Re':kernels.residual_update(R,E,B,C,Y,Z,j)
        L=eye_d-B
        # Recompute after the coefficient sweep to give state kernels a fresh
        # residual independent of the incremental coefficient cache.
        E=np.asfortranarray(Y @ L.T-Z @ C.T if form=='St' else (Y-Z @ C.T) @ L.T)
        neval=kernels.states_sweep_with_logs(h,E,psi,priors.h0_mean,priors.h0_var,
            priors.a_psi,priors.b_psi,rng,h_steps,h_block_size,log_squared_workspace)
        evalsum+=neval
        if it+1==warmup: warmup_seconds=perf_counter()-t0
        if it>=warmup and (it-warmup+1)%thin==0:
            if form=='St':
                out['Theta'][saved]=solve_triangular(L,C,lower=True,unit_diagonal=True,check_finite=False)
                out['Theta_tilde'][saved]=C
            else:
                out['Theta'][saved]=C; out['Theta_tilde'][saved]=L @ C
            out['B'][saved]=B; out['psi'][saved]=psi
            # successive mean over retained draws: m_k = m_{k-1} + (h_k - m_{k-1}) / k
            out['h_mean']+=(h-out['h_mean'])/(saved+1)
            if store_h_draws and (saved+1)%h_store_every==0:out['h'][(saved+1)//h_store_every-1]=h
            out['log_posterior'][saved]=kernels.log_posterior_cached_logs(B,C,h,psi,log_squared_workspace,priors.tau,priors.a_psi,priors.b_psi,priors.h0_mean,priors.h0_var)
            out['h_likelihood_evaluations'][saved]=neval; saved+=1
        if progress is not None and ((it+1)%1000==0 or it+1==total):
            progress(dict(iteration=it+1,total=total,seconds=perf_counter()-t0,psi=psi.tolist()))
    elapsed=perf_counter()-t0
    digest=hashlib.sha256()
    for A in (Y,Z): digest.update(np.asarray(A.shape,dtype=np.int64).tobytes()); digest.update(A.tobytes())
    meta=dict(coefficient_method='joint_row',version=__version__,form=form,state_model='rw',priors=asdict(priors),
              seed=int(seed),warmup=int(warmup),draws=int(draws),thin=int(thin),h_steps=int(h_steps),h_block_size=int(h_block_size),interweave=False,h_store_every=int(h_store_every),store_h_draws=bool(store_h_draws),
              shape_Y=list(Y.shape),shape_Z=list(Z.shape),data_sha256=digest.hexdigest(),
              elapsed_seconds=elapsed,warmup_seconds=warmup_seconds,sampling_seconds=elapsed-warmup_seconds,
              mean_h_likelihood_evaluations_per_sweep=(evalsum/total).tolist(),
              rng_state=rng.bit_generator.state,python=platform.python_version(),numpy=np.__version__,
              target='native '+form+' prior; exact observation likelihood',
              coefficient_backend='batched cross products' if cross_workspace.enabled else 'weighted design fallback',coefficient_fallbacks=coefficient_fallbacks,
              h_sampler='full-path ESS plus conditional bridge ESS' if h_block_size else 'full-path elliptical slice',convergence='not assessed by single-chain sampler')
    return MCMCResult(out,meta,dict(B=B,C=C,h=h,psi=psi))


def build_z(y, x, r):
    y = np.asarray(y, dtype=float)
    W = y if x is None else np.hstack([y, np.asarray(x, dtype=float)])
    n, K_block = W.shape
    idx = np.arange(r, n)
    Z = np.ones((idx.size, 1 + r * K_block))
    for ell in range(1, r + 1):
        Z[:, 1 + (ell - 1) * K_block:1 + ell * K_block] = W[idx - ell]
    return Z, y[idx]


def fit_mcmc(y, x=None, r=1, *, form='St', **kwargs):
    """MCMC for VAR-SV
    Coefficient columns of Theta / Theta_tilde: [1, z_{t-1}].
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 2:
        raise ValueError('y must be an (n, d) matrix')
    if x is not None:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[1] == 0:
            x = None
    Z, Y = build_z(y, x, int(r))
    res = sample(Y, Z, form=form, **kwargs)
    res.metadata.update(r=int(r), p=0 if x is None else int(x.shape[1]),
                        design='z_t=(1, y_{t-1}, x_{t-1}, ..., y_{t-r}, x_{t-r})')
    return res


def simulate(T=120,d=3,seed=20260930,psi=.02,dependence=.3):
    rng=np.random.default_rng(seed); K=d+1
    Theta=np.column_stack((.3*np.eye(d)+rng.normal(0,.04,(d,d)),rng.normal(0,.1,d)))
    B=np.tril(rng.normal(0,dependence,(d,d)),-1); L=np.eye(d)-B
    h=np.empty((T+1,d)); h[0]=rng.normal(0,.1,d)
    h[1:]=h[0]+np.cumsum(rng.normal(0,np.sqrt(psi),(T,d)),axis=0)
    y=np.zeros((T+1,d)); Z=np.empty((T,K))
    for t in range(T):
        Z[t]=np.r_[y[t],1.]
        e=np.exp(h[t+1]/2)*rng.standard_normal(d)
        y[t+1]=Theta @ Z[t]+solve_triangular(L,e,lower=True,unit_diagonal=True)
    return dict(Y=y[1:],Z=Z,Theta=Theta,Theta_tilde=L @ Theta,B=B,h=h,psi=np.full(d,psi))


def warmup_compiler():
    D=simulate(T=4,d=2,seed=0)
    for form in ('St','Re'):
        sample(D['Y'],D['Z'],form=form,warmup=1,draws=1,seed=0)
