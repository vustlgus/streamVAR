"""Float64 kernels. No fastmath, altered targets, or additional thinning."""
import numpy as np
from numba import njit

@njit(cache=True)
def log_squared(e):
    a=np.empty(len(e))
    for i in range(len(e)):
        a[i]=2*np.log(abs(e[i])) if e[i]!=0. else -np.inf
    return a

@njit(cache=True)
def ll_cached(v, loge2):
    sh=0.;penalty=0.
    for i in range(len(v)):
        if not np.isfinite(v[i]):return -np.inf
        sh+=v[i]
        if loge2[i]!=-np.inf:penalty+=np.exp(loge2[i]-v[i])
    ans=-.5*(sh+penalty)
    return ans if np.isfinite(ans) else -np.inf

@njit(cache=True)
def ellipse_ll(mean,center,nu,c,s,out,loge2,offset,level):
    sh=0.;penalty=0.
    for i in range(len(out)):
        x=mean[i]+center[i]*c+nu[i]*s
        out[i]=x
        if i>=offset:
            if not np.isfinite(x):return -np.inf
            sh+=x
    # The remaining terms are nonnegative. A conservative roundoff margin
    # permits early rejection without approximating the likelihood.
    limit=-2*level-sh
    margin=32*np.finfo(np.float64).eps*(1+abs(2*level)+abs(sh))
    for i in range(offset,len(out)):
        if loge2[i-offset]!=-np.inf:penalty+=np.exp(loge2[i-offset]-out[i])
        if penalty>limit+margin:return -np.inf
    ans=-.5*(sh+penalty)
    return ans if np.isfinite(ans) else -np.inf

@njit(cache=True)
def global_cached(h,loge2,psi,mu,var,rng,max_evals):
    n=len(h);nu=np.empty(n)
    nu[0]=np.sqrt(var)*rng.standard_normal()
    walk=np.cumsum(np.sqrt(psi)*rng.standard_normal(n-1))
    nu[1:]=nu[0]+walk
    center=h-mu;mean=np.full(n,mu);proposal=np.empty(n)
    old=ll_cached(h[1:],loge2)
    if not np.isfinite(old):raise ValueError('nonfinite current SV likelihood')
    level=old+np.log(max(rng.random(),np.finfo(np.float64).tiny))
    angle=rng.uniform(0.,2*np.pi);left=angle-2*np.pi;right=angle
    for k in range(1,max_evals+1):
        if ellipse_ll(mean,center,nu,np.cos(angle),np.sin(angle),proposal,loge2,1,level)>=level:
            return proposal,k
        if angle<0:left=angle
        else:right=angle
        angle=rng.uniform(left,right)
    raise ValueError('global ESS guard exhausted')

@njit(cache=True)
def block_cached(h,loge2,psi,mu,var,rng,block_size,max_evals):
    h=h.copy();T=len(h)-1;count=0
    precision=1/var+1/psi
    h[0]=(mu/var+h[1]/psi)/precision+rng.standard_normal()/np.sqrt(precision)
    # Allocate once per equation, then reuse buffers across all bridge blocks.
    cap=min(block_size,T)
    walk=np.empty(cap+1);mean_buffer=np.empty(cap);nu_buffer=np.empty(cap)
    centered_buffer=np.empty(cap);proposal_buffer=np.empty(cap)
    root_psi=np.sqrt(psi)
    for start in range(1,T+1,block_size):
        end=min(start+block_size,T+1);n=end-start
        total=0.
        for i in range(n+1 if end<=T else n):
            total+=root_psi*rng.standard_normal();walk[i]=total
        mean=mean_buffer[:n];nu=nu_buffer[:n]
        centered=centered_buffer[:n];proposal=proposal_buffer[:n]
        for i in range(n):
            if end<=T:
                frac=(i+1)/(n+1)
                mean[i]=h[start-1]+(h[end]-h[start-1])*frac
                nu[i]=walk[i]-frac*walk[n]
            else:
                mean[i]=h[start-1];nu[i]=walk[i]
            centered[i]=h[start+i]-mean[i]
        le=loge2[start-1:end-1]
        level=ll_cached(h[start:end],le)+np.log(max(rng.random(),np.finfo(np.float64).tiny))
        angle=rng.uniform(0.,2*np.pi);left=angle-2*np.pi;right=angle
        accepted=False
        for k in range(1,max_evals+1):
            if ellipse_ll(mean,centered,nu,np.cos(angle),np.sin(angle),proposal,le,0,level)>=level:
                h[start:end]=proposal;count+=k;accepted=True;break
            if angle<0:left=angle
            else:right=angle
            angle=rng.uniform(left,right)
        if not accepted:raise ValueError('block ESS guard exhausted')
    return h,count

def elliptical_h(h,residual,psi,priors,rng,max_evals=10000):
    return global_cached(h,log_squared(residual),psi,priors.h0_mean,priors.h0_var,rng,max_evals)

def elliptical_h_blocks(h,residual,psi,priors,rng,block_size=32,max_evals=10000):
    return block_cached(h,log_squared(residual),psi,priors.h0_mean,priors.h0_var,rng,block_size,max_evals)

@njit(cache=True)
def states_sweep(h,E,psi,mu,var,a,b,rng,h_steps,block_size):
    cache=np.empty_like(E)
    return states_sweep_with_logs(h,E,psi,mu,var,a,b,rng,h_steps,block_size,cache)

@njit(cache=True)
def states_sweep_with_logs(h,E,psi,mu,var,a,b,rng,h_steps,block_size,cache):
    """Per equation: full-path ESS (h_steps times), bridge-block ESS, psi Gibbs."""
    d=E.shape[1];T=E.shape[0]
    neval=np.zeros(d,dtype=np.int32)
    for j in range(d):
        le=log_squared(E[:,j]);cache[:,j]=le;x=h[:,j].copy()
        for _ in range(h_steps):
            x,n=global_cached(x,le,psi[j],mu,var,rng,10000);neval[j]+=n
        if block_size:
            x,n=block_cached(x,le,psi[j],mu,var,rng,block_size,10000);neval[j]+=n
        # np.sum follows Numba's sequential reduction, so numerical roundoff can
        # differ from NumPy's pairwise sum. The conditional is unchanged.
        increments=0.
        for t in range(1,len(x)):
            delta=x[t]-x[t-1];increments+=delta*delta
        rate=b+.5*increments
        h[:,j]=x
        psi[j]=1./rng.gamma(a+T/2,1./rate)
    return neval

@njit(cache=True)
def gaussian_from_cholesky(C,b,z):
    n=len(b);y=b.copy();mean=np.empty(n);noise=z.copy()
    for i in range(n):
        for k in range(i):y[i]-=C[i,k]*y[k]
        y[i]/=C[i,i]
    for i in range(n-1,-1,-1):
        v=y[i]
        for k in range(i+1,n):v-=C[k,i]*mean[k]
        mean[i]=v/C[i,i]
        for k in range(i+1,n):noise[i]-=C[k,i]*noise[k]
        noise[i]/=C[i,i]
    return mean+noise

@njit(cache=True)
def residual_update(R,E,B,C,Y,Z,j):
    # Only column j of R changes; only row j of B changes. Rebase R,E at
    # every sweep to prevent accumulation of cache roundoff across sweeps.
    T=len(Y);fitted=np.zeros(T);delta=np.empty(T)
    for k in range(Z.shape[1]):
        ck=C[j,k]
        for t in range(T):fitted[t]+=Z[t,k]*ck
    for t in range(T):
        r=Y[t,j]-fitted[t];delta[t]=r-R[t,j];R[t,j]=r;E[t,j]=r
    for k in range(j+1,len(B)):
        beta=B[k,j]
        for t in range(T):E[t,k]-=delta[t]*beta
    for k in range(j):
        beta=B[j,k]
        for t in range(T):E[t,j]-=R[t,k]*beta

@njit(cache=True)
def downstream_vectors(W,E,B,fitted,j):
    T=W.shape[0];d=W.shape[1];q=np.zeros(T);u=np.zeros(T)
    for k in range(j+1,d):
        beta=B[k,j]
        for t in range(T):
            w=W[t,k]
            q[t]+=w*beta*beta
            u[t]+=w*(E[t,k]-fitted[t]*beta)*beta
    return q,u

@njit(cache=True)
def log_posterior_cached(B,C,h,psi,E,tau,a,b,mu,var):
    value=-.5*(np.sum(C*C)+np.sum(B*B))/tau
    value-=.5*np.sum((h[0]-mu)**2)/var
    for j in range(len(psi)):
        increments=0.
        for t in range(1,len(h)):
            delta=h[t,j]-h[t-1,j]
            increments+=delta*delta
        rate=b+.5*increments
        value+=ll_cached(h[1:,j],log_squared(E[:,j]))-(a+(len(h)-1)/2+1)*np.log(psi[j])-rate/psi[j]
    return value

@njit(cache=True)
def log_posterior_cached_logs(B,C,h,psi,logs,tau,a,b,mu,var):
    value=-.5*(np.sum(C*C)+np.sum(B*B))/tau
    value-=.5*np.sum((h[0]-mu)**2)/var
    for j in range(len(psi)):
        increments=0.
        for t in range(1,len(h)):
            delta=h[t,j]-h[t-1,j]
            increments+=delta*delta
        rate=b+.5*increments
        value+=ll_cached(h[1:,j],logs[:,j])-(a+(len(h)-1)/2+1)*np.log(psi[j])-rate/psi[j]
    return value

@njit(cache=True)
def unpack_cross(packed,ii,jj,p):
    d=packed.shape[1];out=np.empty((d,p,p))
    for eq in range(d):
        for k in range(len(ii)):
            a=ii[k];b=jj[k];v=packed[k,eq]
            out[eq,a,b]=v;out[eq,b,a]=v
    return out

@njit(cache=True)
def unpack_cross_transposed(packed,ii,jj,out):
    for eq in range(packed.shape[0]):
        for k in range(len(ii)):
            a=ii[k];b=jj[k];v=packed[eq,k]
            out[eq,a,b]=v;out[eq,b,a]=v
    return out

@njit(cache=True)
def st_cross_parameters(cross,d,K,tau,j):
    n=j+K;P=np.empty((n,n));b=np.empty(n)
    for a in range(n):
        ia=a if a<j else d+a-j
        b[a]=cross[j,ia,j]
        for c in range(n):
            ic=c if c<j else d+c-j
            P[a,c]=cross[j,ia,ic]
        P[a,a]+=1./tau
    return P,b

@njit(cache=True)
def re_cross_parameters(cross,B,C,tau,j):
    d,K=C.shape;n=j+K;P=np.zeros((n,n));b=np.empty(n)
    # Own-equation blocks, using current earlier rows of Theta.
    zx=np.empty((K,j))
    for a in range(K):
        for l in range(j):
            v=cross[j,d+a,l]
            for q in range(K):v-=cross[j,d+a,d+q]*C[l,q]
            zx[a,l]=v;P[j+a,l]=v;P[l,j+a]=v
        b[j+a]=cross[j,d+a,j]
        for q in range(K):P[j+a,j+q]=cross[j,d+a,d+q]
    for a in range(j):
        v=cross[j,a,j]
        for q in range(K):v-=C[a,q]*cross[j,d+q,j]
        b[a]=v
        for l in range(a+1):
            v=cross[j,a,l]
            for q in range(K):v-=cross[j,a,d+q]*C[l,q]
            for q in range(K):v-=C[a,q]*zx[q,l]
            P[a,l]=v;P[l,a]=v
    # Every downstream equation contributes exactly as in the reference Gibbs
    # conditional. No row is replaced by its expectation or held at stale C.
    native=np.empty(K)
    for k in range(j+1,d):
        beta=B[k,j]
        for q in range(K):
            v=C[k,q]
            for l in range(k):
                if l!=j:v-=B[k,l]*C[l,q]
            native[q]=v
        for a in range(K):
            v=cross[k,d+a,k]
            for l in range(k):v-=B[k,l]*cross[k,d+a,l]
            for q in range(K):v-=cross[k,d+a,d+q]*native[q]
            b[j+a]-=beta*v
            for q in range(K):P[j+a,j+q]+=beta*beta*cross[k,d+a,d+q]
    for a in range(n):P[a,a]+=1./tau
    return P,b

@njit(cache=True)
def coefficient_sweep(cross,B,C,tau,rng,structural,start=0):
    d,K=C.shape
    for j in range(start,d):
        if structural:P,b=st_cross_parameters(cross,d,K,tau,j)
        else:P,b=re_cross_parameters(cross,B,C,tau,j)
        try:
            factor=np.linalg.cholesky(P)
        except Exception:
            # No random draw or row mutation for the failed factorization.
            # Python resumes this exact row with the direct weighted design.
            return j
        v=gaussian_from_cholesky(factor,b,rng.standard_normal(j+K))
        for q in range(j):B[j,q]=v[q]
        for q in range(K):C[j,q]=v[j+q]
    return d
