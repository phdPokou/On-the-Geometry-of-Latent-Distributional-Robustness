#!/usr/bin/env python3
"""ORIJ Section 5 V5: auditable discrete latent KL--CVaR experiments.

Research scope
--------------
The reference law in every reported optimization is the FINITE empirical
measure supported on the stored positive latent scales, not automatically
on the continuous fitted model. Default latent estimation is a clearly
labelled LOGNORMAL RADIAL PROXY (NOT the full Bånkestad et al. VEP).
Alternatively, --external-scales accepts an external labelled CSV of latent
draws (columns dgp, seed, xi), e.g. from a separately validated VEP estimator. It does not
constitute VEP training or replace any structural parameter estimation.

Every scalar risk coefficient is bracketed by a feasible KL primal law and
an entropic dual value. Each portfolio receives a feasible upper objective
and a supporting-hyperplane lower bound from a linear oracle on the capped
simplex. Unsupported claims about continuum-SAA convergence are avoided.

Outputs are written to CSVs, source CSVs behind each figure, optional plots,
per-seed scenario data, method-specific diagnostics and a provenance manifest.

Dependencies: numpy, scipy, pandas, matplotlib. No GPU or CVXPY required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import tempfile
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from scipy.sparse import csr_matrix, hstack, identity

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VERSION = "ORIJ-Section5-V5-discrete-auditable-1.0"
CHECKPOINT_REVISION = "V5.1-atomic-block-recovery"
PHI0 = 1.0 / math.sqrt(2.0 * math.pi)


def empirical_cvar(losses: np.ndarray, beta: float) -> float:
    """Exact Rockafellar--Uryasev empirical CVaR, including fractional tail."""
    z = np.sort(np.asarray(losses, float).reshape(-1))[::-1]
    if not len(z) or not (0 < beta < 1):
        raise ValueError("CVaR requires a nonempty sample and 0<beta<1")
    k = (1.0 - beta) * len(z)
    whole = min(int(math.floor(k)), len(z))
    rest = k - whole
    top = float(np.sum(z[:whole]))
    if rest > 1e-12 and whole < len(z):
        top += rest * float(z[whole])
    return float(top / k)


def safe_psd(x: np.ndarray, floor: float = 1e-10) -> tuple[np.ndarray, float]:
    a = (np.asarray(x, float) + np.asarray(x, float).T) * 0.5
    eig = np.linalg.eigvalsh(a)
    added = max(0., floor - float(eig.min()))
    return a + added * np.eye(len(a)), added


def sample_structure(train: np.ndarray, shrinkage: float) -> tuple[np.ndarray,np.ndarray,float]:
    mu = np.mean(train, axis=0)
    s = np.cov(train, rowvar=False, ddof=1)
    s = (1-shrinkage)*s + shrinkage*np.diag(np.diag(s))
    cov, jitter = safe_psd(s)
    return mu, cov, jitter


def gaussian_excess(a: float, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """g(a,xi)=E[(sqrt(xi)Z-a)+], and partial_a g=-P(sqrt(xi)Z>a)."""
    xi = np.asarray(xi, float)
    s = np.sqrt(xi)
    g = np.maximum(-a, 0.) * np.ones_like(s)
    da = np.where(a < 0, -1., 0.) * np.ones_like(s)
    pos = s > 0
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        z = a / s[pos]
        survival = special.ndtr(-z)
        g[pos] = np.maximum(s[pos]*np.exp(-z*z/2)*PHI0 - a*survival, 0.)
        da[pos] = -survival
    return g, da


def normal_mixture_cvar(scales: np.ndarray, probabilities: np.ndarray, beta: float) -> float:
    xi = np.asarray(scales, float); p = np.asarray(probabilities,float)
    if not len(xi) or np.any(xi < 0) or np.any(p < 0) or abs(p.sum()-1)>1e-8:
        raise ValueError("Invalid mixing law")
    maxsd = math.sqrt(float(np.max(xi)))
    if maxsd == 0: return 0.
    positive = xi > 0
    sd = np.sqrt(xi[positive])
    def cdf(a):
        return float(np.sum(p[positive]*special.ndtr(a/sd)) +
                     np.sum(p[~positive])*(1.0 if a >= 0 else 0.0))
    neg_zero = float(np.sum(p[positive])*0.5)
    pos_zero = neg_zero + float(np.sum(p[~positive]))
    if neg_zero <= beta <= pos_zero:
        threshold = 0.
    else:
        b = max(1., maxsd*(abs(float(stats.norm.ppf(beta)))+12.))
        threshold = float(optimize.brentq(lambda a: cdf(a)-beta, -b, b, xtol=1e-12))
    g,_ = gaussian_excess(threshold,xi)
    return float(threshold + np.dot(p,g)/(1-beta))


def kl_div(p: np.ndarray, w: np.ndarray) -> float:
    idx = p > 0
    return float(np.sum(special.xlogy(p[idx], p[idx]/w[idx])))


def make_weights(xi: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    u, counts = np.unique(np.asarray(xi,float),return_counts=True)
    if len(u)==0 or np.any(~np.isfinite(u)) or np.any(u < 0):
        raise ValueError("Scenario scales must be nonnegative finite numbers")
    return u, counts.astype(float)/len(xi)


@dataclass
class ScalarResult:
    epsilon: float
    kappa_lower: float
    kappa_upper: float
    kappa_mid: float
    certificate_gap: float
    certified: bool
    a: float
    rho: float
    kl_adversary: float
    ess: float
    max_weight: float
    iterations: int
    status: str
    runtime_sec: float
    starts: int


def scalar_kl_cvar(scales: np.ndarray, beta: float, epsilon: float,
                   tol: float=1e-6, starts: int=5,
                   record_path: bool=False) -> tuple[ScalarResult,np.ndarray,list[dict]]:
    """Exact discrete KL-CVaR, numerical primal/dual interval and adversary."""
    t0=time.perf_counter()
    u, w=make_weights(scales)
    if not 0 < beta < 1 or epsilon < 0:raise ValueError("Invalid beta or radius")
    if len(u)==1:
        v=normal_mixture_cvar(u,w,beta)
        return ScalarResult(epsilon,v,v,v,0.,True,0.,math.nan,0.,1.,1.,0,"singleton",time.perf_counter()-t0,0),w,[]
    imax=int(np.argmax(u)); mass=float(w[imax]); sat=-math.log(mass)
    if epsilon <= 1e-14:
        v=normal_mixture_cvar(u,w,beta)
        return ScalarResult(epsilon,v,v,v,0.,True,0.,math.inf,0.,float(1/np.sum(w*w)),float(max(w)),0,"nominal",time.perf_counter()-t0,0),w,[]
    if epsilon >= sat:
        v=math.sqrt(float(u.max())) * stats.norm.pdf(stats.norm.ppf(beta)) / (1-beta)
        p=np.zeros(len(u));p[imax]=1.
        return ScalarResult(epsilon,v,v,v,0.,True,float(math.sqrt(u.max())*stats.norm.ppf(beta)),0.,sat,1.,1.,0,"saturated",time.perf_counter()-t0,0),p,[]
    lnw=np.log(w)
    maxsd=math.sqrt(float(u.max()))
    abar=max(1e-6, maxsd*(abs(float(stats.norm.ppf(beta)))+10.))
    base=normal_mixture_cvar(u,w,beta)
    init_rhos=np.geomspace(max(maxsd*0.04,1e-5),max(maxsd*15,0.2),max(2,starts))
    zmin,zmax=math.log(1e-10),math.log(1e6)
    all_paths=[]; candidates=[]
    def eval_fg(v):
        a=float(v[0]);rho=math.exp(float(v[1]));g,da=gaussian_excess(a,u)
        logit=lnw+g/rho; logz=float(special.logsumexp(logit))
        p=np.exp(logit-logz)
        e_g=float(np.dot(p,g)); KL=float(np.dot(p, g/rho)-logz)
        val=a+rho*(epsilon+logz)/(1-beta)
        grad_a=1.+float(np.dot(p,da))/(1-beta)
        grad_logrho=rho*(epsilon-KL)/(1-beta)
        return float(val),np.array([grad_a,grad_logrho]),p,KL
    for k,r0 in enumerate(init_rhos):
        init=np.array([max(0.,min(base,abar)),math.log(r0)])
        hist=[]
        def fg(v):
            v0,d0,_,_=eval_fg(v)
            return v0,d0
        def cb(v):
            obj,_,_,KL=eval_fg(v)
            hist.append(dict(start=k,iteration=len(hist)+1,objective=obj,threshold=float(v[0]),rho=math.exp(float(v[1])),kl_tilt=KL))
        res=optimize.minimize(fg,init,method="L-BFGS-B",jac=True,
                 bounds=[(-abar,abar),(zmin,zmax)],callback=cb,
                 options=dict(maxiter=400,ftol=1e-13,gtol=1e-11,maxls=40))
        val,_,p,KL=eval_fg(res.x)
        candidates.append((val,res,p,KL,k))
        if record_path:all_paths.extend(hist)
    upper,res,p_tilt,tilt_kl,best_start=min(candidates,key=lambda v:v[0])
    a=float(res.x[0]);rho=math.exp(float(res.x[1]))
    # A feasible adversarial law is REQUIRED for a valid primal lower bound.
    if tilt_kl > epsilon:
        lo,hi=0.,1.
        for _ in range(72):
            mid=(lo+hi)/2
            p0=(1-mid)*w+mid*p_tilt
            if kl_div(p0,w) <= epsilon:lo=mid
            else:hi=mid
        p=(1-lo)*w+lo*p_tilt
    else:p=p_tilt.copy()
    # Conservative tiny shrink if floating-point feasibility remains marginal.
    if kl_div(p,w) > epsilon:
        lo,hi=0.,1.
        for _ in range(72):
            mid=(lo+hi)/2.
            if kl_div((1-mid)*w+mid*p,w)<=epsilon:lo=mid
            else:hi=mid
        p=(1-lo)*w+lo*p
    lower=normal_mixture_cvar(u,p,beta)
    # Nominal law is always feasible, so improve the bound if necessary.
    nom=normal_mixture_cvar(u,w,beta)
    if nom>lower:
        p=w.copy(); lower=nom
    gap=max(0.,upper-lower)
    certified=bool(np.isfinite(gap) and gap <= tol * max(1.,abs(upper)))
    stat= "certified" if certified else "uncertified"
    if upper + 1e-8 < lower:
        stat="NUMERICAL_PRIMAL_DUAL_INVERSION";certified=False
    result=ScalarResult(epsilon,lower,upper,(lower+upper)/2,gap,certified,a,rho,kl_div(p,w),float(1/np.sum(p*p)),float(p.max()),int(res.nit),stat,time.perf_counter()-t0,len(candidates))
    return result,p,all_paths


def simplex_linear_oracle(grad: np.ndarray, lower: float, upper: float) -> np.ndarray:
    d=len(grad)
    if d*lower > 1+1e-10 or d*upper < 1-1e-10:
        raise ValueError("Infeasible capped simplex")
    x=np.full(d,lower,dtype=float)
    left=1-d*lower
    for idx in np.argsort(grad,kind="stable"):
        delta=min(left,upper-lower)
        x[idx]+=delta;left-=delta
        if left<=1e-12:break
    if left>1e-9:raise RuntimeError("Linear oracle failed")
    return x


@dataclass
class PortfolioResult:
    weights: np.ndarray
    objective: float
    lower_bound: float
    fw_gap: float
    feasible: bool
    solver_success: bool
    iterations: int
    message: str
    runtime_sec: float


def solve_portfolio(mu: np.ndarray,sigma: np.ndarray,kappa: float,
                    lower: float=0.,upper: float=0.35,
                    init: Optional[np.ndarray]=None) -> PortfolioResult:
    """Convex portfolio, SLSQP candidate plus GLOBAL Frank--Wolfe gap."""
    start=time.perf_counter(); d=len(mu)
    if kappa < 0:raise ValueError("Risk coefficient must be nonnegative")
    sig,_=safe_psd(sigma)
    if init is None:init=np.full(d,1/d)
    def fgrad(x):
        sx=math.sqrt(max(0.,float(x@sig@x)))
        if sx < 1e-15:raise ValueError("Degenerate norm; require positive definite Sigma")
        obj=float(-np.dot(mu,x)+kappa*sx)
        grad=-mu+kappa*(sig@x)/sx
        return obj,grad
    constraints={"type":"eq","fun":lambda x: float(np.sum(x)-1),"jac":lambda x:np.ones(d)}
    res=optimize.minimize(fgrad,np.asarray(init,float),method="SLSQP",jac=True,
                         bounds=[(lower,upper)]*d,constraints=[constraints],
                         options={"maxiter":750,"ftol":1e-13})
    x=np.asarray(res.x,float)
    f,g=fgrad(x)
    y=simplex_linear_oracle(g,lower,upper)
    gap=max(0.,float(np.dot(g,x-y)))
    feas=abs(x.sum()-1)<1e-8 and x.min()>=lower-1e-8 and x.max()<=upper+1e-8
    return PortfolioResult(x,f,f-gap,gap,bool(feas),bool(res.success),int(res.nit),str(res.message),time.perf_counter()-start)


def portfolio_optimum_bracket(mu: np.ndarray, sigma: np.ndarray,
                              kappa_lo: float,kappa_hi: float,
                              x:np.ndarray,lower:float,upper:float)->tuple[float,float,float]:
    """Certified bracket on the TRUE discrete robust portfolio optimum.

    For any feasible x, f_{khi}(x) upper-bounds v_kappa. The supporting
    hyperplane of the convex f_{klo} at x, minimized EXACTLY over X via
    the capped-simplex linear oracle, is a lower bound on min_X f_{klo}
    and hence on v_kappa. No reliance on a solver's success flag.
    """
    sig,_=safe_psd(sigma)
    sx=math.sqrt(float(x@sig@x))
    if sx<=0:raise ValueError('Nonpositive portfolio scale')
    lo_at_x=float(-mu@x+kappa_lo*sx)
    grad=-mu+kappa_lo*(sig@x)/sx
    vertex=simplex_linear_oracle(grad,lower,upper)
    lo=float(lo_at_x+grad@(vertex-x))
    hi=float(-mu@x+kappa_hi*sx)
    return lo,hi,max(0.,hi-lo)


def solve_empirical_cvar_lp(train: np.ndarray,beta: float,lower:float,upper:float)->PortfolioResult:
    """LP: min VaR + sum positive losses / [(1-beta)n], exact empirical CVaR."""
    t0=time.perf_counter(); n,d=train.shape
    c=np.r_[np.zeros(d),1.,np.full(n,1./((1-beta)*n))]
    # -Yx -a-z <=0
    mat=hstack([csr_matrix(-train),csr_matrix(-np.ones((n,1))),-identity(n,format="csr")],format="csr")
    eq=np.zeros((1,d+1+n));eq[0,:d]=1
    bounds=[(lower,upper)]*d+[(None,None)]+[(0,None)]*n
    res=optimize.linprog(c,A_ub=mat,b_ub=np.zeros(n),A_eq=eq,b_eq=[1],bounds=bounds,method="highs")
    if not res.success:raise RuntimeError(f"Empirical CVaR LP failed: {res.message}")
    x=res.x[:d]; v=empirical_cvar(-(train@x),beta)
    return PortfolioResult(x,v,v,0.,True,True,int(res.nit),"LP-highs-optimal",time.perf_counter()-t0)


def generate_market(dgp: str,n: int,d: int,seed: int)->np.ndarray:
    """Independent synthetic dates, identical latent parameter seed within a DGP."""
    rng=np.random.default_rng(seed)
    annual_mu=np.linspace(.035,.11,d)+rng.normal(0,.006,d)
    mu=annual_mu/252
    B=rng.normal(size=(d,3));sig=B@np.diag([.00011,.00007,.00004])@B.T
    sig+=np.diag(rng.uniform(.00003,.00010,d))
    cor=sig/np.sqrt(np.outer(np.diag(sig),np.diag(sig)))
    cor=.75*cor+.25*np.eye(d)
    vol=np.linspace(.12,.28,d)/math.sqrt(252)
    sig,_=safe_psd(cor*np.outer(vol,vol))
    z=rng.standard_normal((n,d))@np.linalg.cholesky(sig).T
    if dgp=="gaussian":return mu+z
    if dgp=="student_t":return mu+np.sqrt(3/rng.chisquare(5,size=n))[:,None]*z
    if dgp=="variance_contamination":
        xi=np.where(rng.uniform(size=n)<.08,9.,1.)
        return mu+np.sqrt(xi)[:,None]*z
    if dgp=="mean_contamination":
        direction=np.linspace(.4,1.,d);direction/=np.linalg.norm(direction)
        shift=-1.5*np.mean(np.sqrt(np.diag(sig)))*direction
        flag=rng.uniform(size=n)<.08
        return mu+z+flag[:,None]*shift
    if dgp=="crisis_regime":
        flag=rng.uniform(size=n)<.1
        direction=np.ones(d)/math.sqrt(d)
        shift=-1.8*np.mean(np.sqrt(np.diag(sig)))*direction
        return mu+z*np.sqrt(np.where(flag,7.,.9))[:,None]+flag[:,None]*shift
    raise ValueError(dgp)


def fit_radial_proxy(train:np.ndarray,mu:np.ndarray,sigma:np.ndarray,
                     n_components:int=3,steps:int=130)->dict:
    """EM lognormal mixture fitted to noisy Mahalanobis proxy. NOT FULL VEP."""
    d=train.shape[1]
    chol=np.linalg.cholesky(sigma)
    radial=np.sum(np.linalg.solve(chol,(train-mu).T).T**2,axis=1)/d
    logr=np.log(np.maximum(radial,1e-10))
    means=np.quantile(logr,np.linspace(.2,.8,n_components))
    vars_=np.full(n_components,max(np.var(logr),.15))
    w=np.full(n_components,1/n_components)
    for _ in range(steps):
        ll=np.array([np.log(max(w[j],1e-15)) + stats.norm.logpdf(logr,means[j],math.sqrt(vars_[j])) for j in range(n_components)]).T
        resp=np.exp(ll-special.logsumexp(ll,axis=1,keepdims=True))
        nk=np.maximum(resp.sum(axis=0),1e-8); w=nk/nk.sum()
        means=np.sum(resp*logr[:,None],axis=0)/nk
        vars_=np.maximum(np.sum(resp*(logr[:,None]-means)**2,axis=0)/nk,.02)
    return dict(kind="lognormal_radial_proxy_NOT_VEP",weights=w.tolist(),log_means=means.tolist(),log_sds=np.sqrt(vars_).tolist(),n_train=len(train))


def draw_proxy(fit:dict,n:int,seed:int)->np.ndarray:
    rng=np.random.default_rng(seed)
    w=np.asarray(fit['weights']);m=np.asarray(fit['log_means']);sd=np.asarray(fit['log_sds'])
    k=rng.choice(len(w),size=n,p=w)
    xi=np.exp(m[k]+sd[k]*rng.standard_normal(n))
    if not np.all(np.isfinite(xi)):raise FloatingPointError("Invalid radial scale")
    return xi


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<18),b''):h.update(block)
    return h.hexdigest()


def _atomic_write(destination:Path, writer, attempts:int=6)->None:
    """Durable, atomic whole-file publication on the same filesystem.

    An old valid file is never truncated before its replacement is ready.
    Handles transient antivirus/indexer/Windows file-sharing interference.
    """
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    last=None
    for attempt in range(attempts):
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(prefix=".orij_tmp_", suffix=".tmp",
                                             dir=str(destination.parent), delete=False) as fp:
                tmp=Path(fp.name)
            with tmp.open('w',encoding='utf-8',newline='') as fh:
                writer(fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(str(tmp),str(destination))
            return
        except OSError as exc:
            last=exc
            if tmp is not None:
                try:tmp.unlink(missing_ok=True)
                except OSError:pass
            if attempt+1<attempts:time.sleep(min(.12*2**attempt,2.))
    raise OSError(f"Atomic write failed after {attempts} attempts: {destination}; "
                  f"last_error={last!r}. Check folder permissions, file locks, "
                  f"antivirus/cloud-sync and available disk space.") from last


def dump_table(df:pd.DataFrame,path:Path)->None:
    _atomic_write(path,lambda fp:df.to_csv(fp,index=False,float_format="%.12g"))


def _json_normalize(obj):
    if isinstance(obj,np.generic):return _json_normalize(obj.item())
    if isinstance(obj,dict):return {str(k):_json_normalize(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [_json_normalize(v) for v in obj]
    if isinstance(obj,float) and not math.isfinite(obj):return None
    if isinstance(obj,(str,int,float,bool)) or obj is None:return obj
    raise TypeError(f"Unsupported checkpoint value: {type(obj)}")


def _group_records(records,seed,dgp):
    return [r for r in records if int(r['seed'])==seed and str(r['dgp'])==dgp]


def _block_complete(block,args,seed,dgp,eps):
    """Do not restore a partially written legacy multi-CSV block."""
    def n(k):return len(block.get(k,[]))
    base={'radius':len(eps), 'allocations':len(eps)*args.assets,
          'certificates':len(eps),'calibration':1,'benchmarks':4,
          'benchmark_weights':4*args.assets}
    if dgp in ('variance_contamination','mean_contamination','crisis_regime'):
        base['ablation']=4
    if dgp=='student_t':
        base['saa']=len(args.M_grid)
        # The original script collects its initialisation trace in the first four seeds.
        if (seed-101)//101 < min(args.seeds,4):
            if n('q1')==0:return False
    if any(n(k)!=cnt for k,cnt in base.items()):return False
    rr=block['radius']
    try:
        observed=sorted(float(row['epsilon']) for row in rr)
        if len(observed)!=len(eps) or not np.allclose(observed,eps,rtol=0,atol=1e-12):return False
        if {str(r['method']) for r in block['benchmarks']} != {'equal_weight','minimum_variance','empirical_cvar_lp','latent_kl_discrete'}:return False
    except (ValueError,TypeError,KeyError):return False
    return True


def _protocol_digest(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode('utf8')).hexdigest()


def _checkpoint_name(seed,dgp):
    return f'block_seed{seed:06d}_{dgp}.json'


def _save_block(root,seed,dgp,block,cfg):
    payload={'format':'orij-v5.1-completed-experiment','seed':int(seed),
             'dgp':str(dgp),'protocol_sha256':_protocol_digest(cfg),
             'data':_json_normalize(block)}
    target=root/'checkpoints'/_checkpoint_name(seed,dgp)
    _atomic_write(target,lambda f:json.dump(payload,f,ensure_ascii=False,allow_nan=False))


def _load_blocks(root,cfg,args,seeds,dgps,eps,outcome_keys):
    """Recover atomic journals first, then salvage only COMPLETE legacy groups."""
    restored={}
    ckdir=root/'checkpoints'
    ckdir.mkdir(parents=True,exist_ok=True)
    digest=_protocol_digest(cfg)
    for seed in seeds:
        for dgp in dgps:
            path=ckdir/_checkpoint_name(seed,dgp)
            if not path.exists():continue
            try:
                block=json.loads(path.read_text(encoding='utf8'))
                if (block.get('protocol_sha256')!=digest or
                    block.get('seed')!=seed or block.get('dgp')!=dgp or
                    not _block_complete(block['data'],args,seed,dgp,eps)):
                    raise ValueError('checkpoint integrity/protocol validation failed')
                restored[(seed,dgp)]=block['data']
            except (ValueError,KeyError,OSError,TypeError) as exc:
                raise RuntimeError(f'Invalid atomic checkpoint {path}; refusing unsafe resume: {exc}') from exc
    legacy={}
    for key in outcome_keys:
        path=root/'csv'/f'raw_{key}_checkpoint.csv'
        if not path.exists():legacy[key]=[];continue
        try:
            frame=pd.read_csv(path)
            if not {'seed','dgp'}.issubset(frame.columns):raise ValueError('missing seed/dgp columns')
            legacy[key]=frame.to_dict('records')
        except (OSError,ValueError,pd.errors.ParserError,pd.errors.EmptyDataError) as exc:
            print(f'WARNING: damaged legacy CSV ignored: {path.name}: {exc}',flush=True)
            legacy[key]=[]
    salvaged=0
    for seed in seeds:
        for dgp in dgps:
            if (seed,dgp) in restored:continue
            block={key:_group_records(legacy[key],seed,dgp) for key in outcome_keys}
            if not _block_complete(block,args,seed,dgp,eps):continue
            _save_block(root,seed,dgp,block,cfg)
            restored[(seed,dgp)]=block
            salvaged+=1
    result={key:[] for key in outcome_keys}
    for seed in seeds:
        for dgp in dgps:
            block=restored.get((seed,dgp))
            if block is not None:
                for key in outcome_keys:result[key].extend(block.get(key,[]))
    print(f'RESUME: {len(restored)} complete blocks recovered '
          f'({salvaged} imported from legacy CSVs), '
          f'{len(seeds)*len(dgps)-len(restored)} blocks to calculate.',flush=True)
    return result,set(restored)


def out_sample(x:np.ndarray,data:np.ndarray,beta:float)->dict:
    # Here observations are linear RETURN SCORES, NOT exact rebalanced wealth.
    r=data@x; losses=-r
    return dict(test_cvar_linear=empirical_cvar(losses,beta),
                test_mean_linear=float(np.mean(r)),test_vol_linear=float(np.std(r,ddof=1)),
                test_var_linear=float(np.quantile(losses,beta)))


def metric_table(raw:pd.DataFrame,keys:list[str],targets:list[str])->pd.DataFrame:
    if raw.empty:return pd.DataFrame()
    out=raw.groupby(keys,dropna=False)[targets].agg(['mean','std','count'])
    out.columns=['_'.join(s) for s in out.columns]
    return out.reset_index()


def chart_data(df:pd.DataFrame,root:Path,name:str)->None:
    dump_table(df,root/'csv'/f'{name}.csv')


def fig_save(fig,root:Path,name:str):
    fig.savefig(root/'figures'/f'{name}.png',dpi=220,bbox_inches='tight')
    fig.savefig(root/'figures'/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)


def make_figures(root:Path)->None:
    c=root/'csv'
    if (c/'fig_q1_initialization_stability.csv').exists():
        d=pd.read_csv(c/'fig_q1_initialization_stability.csv')
        if len(d):
            fig,ax=plt.subplots(figsize=(6.4,4))
            for start,z in d.groupby('start'):
                ax.plot(z.iteration,z.objective_gap,label=f'Start {start}',alpha=.85)
            ax.set(xlabel='Scalar solver iteration',ylabel='Objective relative to best reported dual',title='Scalar optimization starting points')
            if d.start.nunique()<=8:ax.legend(fontsize=7,ncol=2)
            fig_save(fig,root,'fig1_scalar_solver_initializations')
    if (c/'fig_saa_convergence.csv').exists():
        d=pd.read_csv(c/'fig_saa_convergence.csv')
        if len(d):
            z=d.groupby('M').agg(gap=('common_ref_gap','mean'),gap_sd=('common_ref_gap','std'),w=('weight_distance','mean')).reset_index()
            fig,ax=plt.subplots(figsize=(6.4,4));ax.plot(z.M,np.maximum(z.gap,0),'o-',label='Decision regret on frozen discrete reference')
            ax.set(xscale='log',xlabel='Number of latent scenarios',ylabel='Common-reference objective gap')
            fig_save(fig,root,'fig2_finite_scenario_sensitivity')
    if (c/'fig_benchmark_comparison.csv').exists():
        d=pd.read_csv(c/'fig_benchmark_comparison.csv')
        if len(d):
            z=d.groupby('method').test_cvar_linear.agg(['mean','std']).sort_values('mean')
            fig,ax=plt.subplots(figsize=(8,4));ax.bar(z.index,z['mean']);ax.set(ylabel='Mean test CVaR of linear loss',title='Synthetic decision comparison');ax.tick_params(axis='x',rotation=18)
            fig_save(fig,root,'fig3_benchmark_test_cvar')
    if (c/'fig_radius_diagnostics.csv').exists():
        d=pd.read_csv(c/'fig_radius_diagnostics.csv')
        if len(d):
            z=d.groupby('epsilon').agg(kappa=('kappa_upper','mean'),val=('validation_cvar','mean')).reset_index()
            fig,ax=plt.subplots(figsize=(6.4,4));ax.plot(z.epsilon,z.kappa,'o-',label='Robust coefficient');ax2=ax.twinx();ax2.plot(z.epsilon,z.val,'s--',label='Validation CVaR')
            ax.set(xlabel='KL radius',ylabel='Robust coefficient');ax2.set_ylabel('Validation CVaR of linear loss')
            fig_save(fig,root,'fig4_radius_coefficient_validation')
    if (c/'fig_radius_diagnostics.csv').exists():
        d=pd.read_csv(c/'fig_radius_diagnostics.csv')
        z=d.groupby('epsilon').agg(ess=('effective_scenarios','mean'),mass=('max_adversarial_mass','mean')).reset_index()
        fig,ax=plt.subplots(figsize=(6.4,4));ax.plot(z.epsilon,z.ess,'o-');ax.set(xlabel='KL radius',ylabel='Effective number of adversarial scenarios',title='Finite-scenario adversarial concentration')
        fig_save(fig,root,'fig5_adversarial_effective_scenarios')
    if (c/'fig_mean_misspecification_ablation.csv').exists():
        d=pd.read_csv(c/'fig_mean_misspecification_ablation.csv')
        if len(d):
            z=d.groupby(['dgp','method']).test_cvar_linear.mean().unstack()
            fig,ax=plt.subplots(figsize=(7.5,4));z.plot(kind='bar',ax=ax);ax.set(ylabel='Mean test CVaR of linear loss');ax.tick_params(axis='x',rotation=16)
            fig_save(fig,root,'fig6_misspecification_comparison')


def rebuild_from_raw(root:Path)->None:
    """Regenerate plots and summary tables WITHOUT recomputing simulations."""
    c=root/'csv'; t=root/'tables'
    required=['fig_benchmark_comparison.csv','fig_radius_diagnostics.csv','fig_saa_convergence.csv',
              'tab_radius_selection_raw.csv','tab_numerical_certificates_raw.csv']
    missing=[p for p in required if not (c/p).exists()]
    if missing:raise FileNotFoundError(f'Missing raw data for rebuild: {missing}')
    bench=pd.read_csv(c/'fig_benchmark_comparison.csv')
    radius=pd.read_csv(c/'fig_radius_diagnostics.csv')
    saa=pd.read_csv(c/'fig_saa_convergence.csv')
    calibration=pd.read_csv(c/'tab_radius_selection_raw.csv')
    cert=pd.read_csv(c/'tab_numerical_certificates_raw.csv')
    dump_table(metric_table(bench,['dgp','method'],['test_cvar_linear','test_mean_linear','test_vol_linear']),t/'tab_benchmark_metrics.csv')
    dump_table(metric_table(radius,['epsilon'],['kappa_upper','validation_cvar','scalar_gap','portfolio_fw_gap','portfolio_global_gap']),t/'tab_radius_summary.csv')
    dump_table(metric_table(saa,['M'],['common_ref_gap','weight_distance','scalar_gap']),t/'tab_saa_summary.csv')
    dump_table(calibration,t/'tab_radius_selected_per_seed.csv')
    shape_rows=[]
    for (seed,dgp),g in radius.groupby(['seed','dgp']):
        g=g.sort_values('epsilon');ep=g.epsilon.to_numpy(float);lo=g.kappa_lower.to_numpy(float);hi=g.kappa_upper.to_numpy(float)
        slopes=np.diff((lo+hi)/2)/np.diff(ep) if len(ep)>1 else np.array([])
        shape_rows.append(dict(seed=seed,dgp=dgp,monotonicity_interval_violations=int(np.sum(hi[1:]+1e-7<lo[:-1])),concavity_slope_violations=int(np.sum(np.diff(slopes)>1e-5)),min_secant_slope=float(min(slopes)) if len(slopes) else np.nan,max_secant_slope=float(max(slopes)) if len(slopes) else np.nan))
    dump_table(pd.DataFrame(shape_rows),t/'tab_coefficient_shape_checks.csv')
    failures=cert[(cert.scalar_status.isin(['uncertified','NUMERICAL_PRIMAL_DUAL_INVERSION'])) | (~cert.portfolio_feasible.astype(bool)) | (cert.global_gap>1e-5)]
    dump_table(failures,t/'tab_certificate_failures.csv')
    make_figures(root)
    mf=root/'config'/'manifest.json'
    if mf.exists():
        info=json.loads(mf.read_text(encoding='utf8'))
        paths=[p for p in root.rglob('*') if p.is_file() and p!=mf]
        info['artifacts']={str(p.relative_to(root)):sha256(p) for p in sorted(paths)}
        info['last_rebuild_note']='Figures and tables regenerated from frozen raw CSVs; simulation inputs unchanged.'
        mf.write_text(json.dumps(info,indent=2),encoding='utf8')
    print(f'Rebuilt figures and tables from raw CSVs in {root}')


def get_frozen_scales(path:str,seed:int,dgp:str)->np.ndarray:
    p=Path(path)
    if p.suffix.lower() not in ('.csv', '.gz'):
        raise ValueError('Use a labelled CSV with dgp, seed and xi for multi-DGP experiments')
    else:
        dat=pd.read_csv(p)
        if not {'dgp','seed','xi'}.issubset(dat.columns):
            raise ValueError('External latent CSV must have dgp, seed, xi columns to prevent cross-experiment leakage')
        dat=dat[(dat.dgp==dgp) & (dat.seed==seed)]
        if len(dat)==0:raise ValueError(f'No external scales for seed {seed}')
        if 'xi' not in dat.columns:raise ValueError('External CSV needs an xi column (optional seed column)')
        v=dat.xi.to_numpy()
    v=np.asarray(v,float).ravel()
    if np.any(v<0) or not np.all(np.isfinite(v)) or not len(v):raise ValueError('Invalid external scales')
    return v


def run(args):
    tic=time.perf_counter()
    root=Path(args.output).resolve()
    for sub in ('csv','tables','figures','config','scenarios','logs'):(root/sub).mkdir(parents=True,exist_ok=True)
    dgps=['gaussian','student_t','variance_contamination','mean_contamination','crisis_regime']
    seeds=[101+101*i for i in range(args.seeds)]
    eps=sorted(set(float(x) for x in args.epsilon.split(',')))
    if not eps or eps[0]<0:raise ValueError('Invalid radii')
    cfg=dict(version=VERSION,model='fixed_gaussian_kernel_scalar_radial',reference='frozen_discrete',
         latent_estimator='external_frozen_scales' if args.external_scales else 'lognormal_radial_proxy_NOT_VEP',
         profile=args.profile,seed_count=args.seeds,seeds=seeds,epsilon_grid=eps,
         beta=args.beta,train=args.train,validation=args.validation,test=args.test,
         d=args.assets,M=args.M,M_grid=args.M_grid,lower=0.,upper=args.max_weight,
         external_scales=args.external_scales or None,
         scientific_limitation='Outputs are a NEW synthetic experiment; NOT a reproduction of V4b or full VEP.',
         performance_metric='linear_score_-xTy_not_rebalanced_portfolio_logreturn')
    protocol_file=root/'config'/'protocol.json'
    if args.resume:
        if not protocol_file.exists():raise ValueError('--resume requires a prior --checkpoint run and matching protocol')
        old=json.loads(protocol_file.read_text(encoding='utf8'))
        if old!=json.loads(json.dumps(cfg)):raise ValueError('--resume refused: existing protocol differs from requested inputs')
    protocol_file.write_text(json.dumps(cfg,indent=2),encoding='utf8')
    (root/'config'/'environment.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=__import__('scipy').__version__,pandas=pd.__version__,script_sha256=sha256(Path(__file__)),checkpoint_revision=CHECKPOINT_REVISION,elapsed_start=time.time()),indent=2),encoding='utf8')
    outcome_keys=('q1','saa','benchmarks','radius','allocations','ablation','certificates','calibration','benchmark_weights')
    outcomes={key:[] for key in outcome_keys}
    completed=set()
    if args.resume:
        outcomes,completed=_load_blocks(root,cfg,args,seeds,dgps,eps,outcome_keys)
    # A completed block is published as ONE atomic JSON, avoiding inconsistent
    # nine-file CSV snapshots after a Windows I/O interruption.
    def append_cert(seed,dgp,method,eps_val,sc,port):
        outcomes['certificates'].append(dict(seed=seed,dgp=dgp,method=method,epsilon=eps_val,
           scalar_gap=sc.certificate_gap if sc else math.nan,
           scalar_status=sc.status if sc else 'not_applicable',
           portfolio_gap=port.fw_gap,global_gap=(portfolio_optimum_bracket(mu,sigma,sc.kappa_lower,sc.kappa_upper,port.weights,0.,args.max_weight)[2] if sc else math.nan),portfolio_feasible=port.feasible,
           portfolio_solver_success=port.solver_success))
    for iseed,seed in enumerate(seeds,1):
        for dgp in dgps:
            if (seed,dgp) in completed:
                print(f'RESUME SKIP: seed={seed} dgp={dgp}',flush=True)
                continue
            # Offsets mark records produced by this block only.
            block_offsets={key:len(outcomes[key]) for key in outcome_keys}
            start=time.perf_counter()
            y=generate_market(dgp,args.train+args.validation+args.test,args.assets,seed+113)
            train=y[:args.train];val=y[args.train:args.train+args.validation];test=y[-args.test:]
            np.savez_compressed(root/'scenarios'/f'{dgp}_seed{seed}_observations.npz',train=train,validation=val,test=test)
            mu,sigma,jitter=sample_structure(train,.1)
            if args.external_scales:
                xi_all=get_frozen_scales(args.external_scales,seed,dgp)
                if len(xi_all)<args.M:raise ValueError('External scales too few for M')
                xi=xi_all[:args.M]
                fit=dict(kind='external_frozen_scales',source=args.external_scales)
            else:
                fit=fit_radial_proxy(train,mu,sigma)
                xi=draw_proxy(fit,max(args.M,max(args.M_grid)),seed+2931)
            (root/'scenarios'/f'{dgp}_seed{seed}_fit.json').write_text(json.dumps(dict(fit=fit,covariance_jitter=jitter,mu=mu.tolist(),sigma=sigma.tolist()),indent=2),encoding='utf8')
            # Raw latent scenarios for all plots and exact reproduction.
            pd.DataFrame(dict(draw_index=np.arange(len(xi)),xi=xi)).to_csv(root/'scenarios'/f'{dgp}_seed{seed}.csv.gz',compression='gzip',index=False)
            scenarios=xi[:args.M]
            # Identical scenarios for every candidate radius.
            rows=[];x_by_radius={};coeff_by_radius={};p_by_radius={}
            for radius in eps:
                sc,p,hist=scalar_kl_cvar(scenarios,args.beta,radius,tol=args.scalar_tol,starts=args.starts)
                port=solve_portfolio(mu,sigma,sc.kappa_upper,upper=args.max_weight)
                validation=empirical_cvar(-(val@port.weights),args.beta)
                glob_lo,glob_hi,glob_gap=portfolio_optimum_bracket(mu,sigma,sc.kappa_lower,sc.kappa_upper,port.weights,0.,args.max_weight)
                row=dict(seed=seed,dgp=dgp,epsilon=radius,kappa_lower=sc.kappa_lower,kappa_upper=sc.kappa_upper,
                         scalar_gap=sc.certificate_gap,scalar_certified=sc.certified,kl_adversary=sc.kl_adversary,
                         effective_scenarios=sc.ess,max_adversarial_mass=sc.max_weight,
                         portfolio_upper=port.objective,portfolio_linear_lower=port.lower_bound,
                         portfolio_fw_gap=port.fw_gap,portfolio_global_lower=glob_lo,
                         portfolio_global_upper=glob_hi,portfolio_global_gap=glob_gap,validation_cvar=validation,
                         status=sc.status,portfolio_feasible=port.feasible)
                rows.append(row);outcomes['radius'].append(row)
                x_by_radius[radius]=port;coeff_by_radius[radius]=sc;p_by_radius[radius]=p
                for j,weight in enumerate(port.weights):
                    outcomes['allocations'].append(dict(seed=seed,dgp=dgp,epsilon=radius,asset=j,weight=weight))
                append_cert(seed,dgp,'latent_kl',radius,sc,port)
            support,nominal_p=make_weights(scenarios)
            np.savez_compressed(root/'scenarios'/f'{dgp}_seed{seed}_adversarial.npz',
                                support=support,nominal_weights=nominal_p,
                                radii=np.array(eps),adversarial_weights=np.array([p_by_radius[e] for e in eps]))
            # Smallest radius wins validation ties.
            best=min(rows,key=lambda rr:(rr['validation_cvar'],rr['epsilon']))
            er=best['epsilon'];selected=x_by_radius[er]
            outcomes['calibration'].append(dict(seed=seed,dgp=dgp,selected_epsilon=er,
                 validation_selected=best['validation_cvar'],validation_nominal=rows[0]['validation_cvar'],
                 selected_scalar_certified=coeff_by_radius[er].certified))
            # Baselines: named according to what is ACTUALLY optimized.
            equal=np.ones(args.assets)/args.assets
            baselines={'equal_weight':equal}
            minv=solve_portfolio(np.zeros_like(mu),sigma,1.,upper=args.max_weight)
            baselines['minimum_variance']=minv.weights
            nomlp=solve_empirical_cvar_lp(train,args.beta,0.,args.max_weight)
            baselines['empirical_cvar_lp']=nomlp.weights
            baselines['latent_kl_discrete']=selected.weights
            for method,x in baselines.items():
                mt=out_sample(x,test,args.beta)
                outcomes['benchmarks'].append(dict(seed=seed,dgp=dgp,method=method,selected_epsilon=er,**mt))
                for j,weight in enumerate(x):
                    outcomes['benchmark_weights'].append(dict(seed=seed,dgp=dgp,method=method,asset=j,weight=weight))
                if dgp in ('variance_contamination','mean_contamination','crisis_regime'):
                    outcomes['ablation'].append(dict(seed=seed,dgp=dgp,method=method,**mt))
            # Diagnostic SAA controlled, one DGP only to avoid factorial cost.
            if dgp=='student_t':
                ref_sc,_,_=scalar_kl_cvar(scenarios,args.beta,.02,starts=args.starts,tol=args.scalar_tol)
                ref_port=solve_portfolio(mu,sigma,ref_sc.kappa_upper,upper=args.max_weight)
                for m in args.M_grid:
                    u_draw=xi[:m]
                    sc,_,_=scalar_kl_cvar(u_draw,args.beta,.02,starts=args.starts,tol=args.scalar_tol)
                    port=solve_portfolio(mu,sigma,sc.kappa_upper,upper=args.max_weight)
                    # Evaluation on SAME frozen reference as target, not a convergence proof.
                    f_common=lambda x: float(-mu@x+ref_sc.kappa_upper*math.sqrt(x@sigma@x))
                    outcomes['saa'].append(dict(seed=seed,dgp=dgp,M=m,kappa_upper=sc.kappa_upper,
                       scalar_gap=sc.certificate_gap,common_ref_gap=f_common(port.weights)-f_common(ref_port.weights),
                       weight_distance=float(np.linalg.norm(port.weights-ref_port.weights)),
                       portfolio_gap=port.fw_gap,test_cvar_linear=empirical_cvar(-(test@port.weights),args.beta)))
                # Initialization diagnostic for SCALAR optimizer, not 600-iter old solver.
                if iseed<=min(args.seeds,4):
                    sc,p,path=scalar_kl_cvar(scenarios,args.beta,.02,tol=args.scalar_tol,starts=8,record_path=True)
                    for h in path:
                        h.update(seed=seed,dgp=dgp,objective_gap=max(0.,h['objective']-sc.kappa_upper))
                        outcomes['q1'].append(h)
            print(f'[{iseed}/{args.seeds}] {dgp:23s} eps*={er:7.4f} test CVaR={outcomes["benchmarks"][-1]["test_cvar_linear"]:.6g} elapsed={time.perf_counter()-start:.1f}s',flush=True)
            if args.checkpoint:
                block={key:outcomes[key][block_offsets[key]:] for key in outcome_keys}
                if not _block_complete(block,args,seed,dgp,eps):
                    raise RuntimeError(f'Internal block completeness check failed: {seed}, {dgp}')
                _save_block(root,seed,dgp,block,cfg)
                completed.add((seed,dgp))
    # Reconstruct the legacy raw checkpoint CSVs from the COMMITTED blocks only.
    # This runs after all experiments, not once per group.
    if args.checkpoint:
        for key,rs in outcomes.items():
            if rs:dump_table(pd.DataFrame(rs),root/'csv'/f'raw_{key}_checkpoint.csv')
    fn={'q1':'fig_q1_initialization_stability','saa':'fig_saa_convergence','benchmarks':'fig_benchmark_comparison',
        'radius':'fig_radius_diagnostics','allocations':'fig_radius_allocations',
        'ablation':'fig_mean_misspecification_ablation',
        'certificates':'tab_numerical_certificates_raw','calibration':'tab_radius_selection_raw','benchmark_weights':'tab_benchmark_weights_raw'}
    for k,rs in outcomes.items():
        if rs:chart_data(pd.DataFrame(rs),root,fn[k])
    benches=pd.DataFrame(outcomes['benchmarks']);radii=pd.DataFrame(outcomes['radius']);certs=pd.DataFrame(outcomes['certificates'])
    dump_table(metric_table(benches,['dgp','method'],['test_cvar_linear','test_mean_linear','test_vol_linear']),root/'tables'/'tab_benchmark_metrics.csv')
    dump_table(metric_table(radii,['epsilon'],['kappa_upper','validation_cvar','scalar_gap','portfolio_fw_gap','portfolio_global_gap']),root/'tables'/'tab_radius_summary.csv')
    dump_table(metric_table(pd.DataFrame(outcomes['saa']),['M'],['common_ref_gap','weight_distance','scalar_gap']),root/'tables'/'tab_saa_summary.csv')
    dump_table(pd.DataFrame(outcomes['calibration']),root/'tables'/'tab_radius_selected_per_seed.csv')
    shape_rows=[]
    for (seed,dgp),g in radii.groupby(['seed','dgp']):
        g=g.sort_values('epsilon')
        ep=g.epsilon.to_numpy(float)
        lower_=g.kappa_lower.to_numpy(float)
        upper_=g.kappa_upper.to_numpy(float)
        avg_=(lower_+upper_)/2
        slopes=np.diff(avg_)/np.diff(ep) if len(ep)>1 else np.array([])
        shape_rows.append(dict(seed=seed,dgp=dgp,
             monotonicity_interval_violations=int(np.sum(upper_[1:]+1e-7 < lower_[:-1])),
             concavity_slope_violations=int(np.sum(np.diff(slopes)>1e-5)),
             min_secant_slope=float(min(slopes)) if len(slopes) else np.nan,
             max_secant_slope=float(max(slopes)) if len(slopes) else np.nan))
    dump_table(pd.DataFrame(shape_rows),root/'tables'/'tab_coefficient_shape_checks.csv')

    failures=certs[(certs.scalar_status.isin(['uncertified','NUMERICAL_PRIMAL_DUAL_INVERSION'])) | (~certs.portfolio_feasible) | (certs.global_gap>args.portfolio_tol)]
    dump_table(failures,root/'tables'/'tab_certificate_failures.csv')
    if not args.no_figures:make_figures(root)
    out_paths=[p for p in root.rglob('*') if p.is_file() and 'manifest.json' not in str(p)]
    manifest=dict(version=VERSION,checkpoint_revision=CHECKPOINT_REVISION,status='completed_with_certificate_warnings' if len(failures) else 'completed',
          elapsed_seconds=time.perf_counter()-tic,n_seeds=args.seeds,
          n_solver_certification_failures=len(failures),
          warning='No guarantee of agreement with V4b figures. No continuum optimization convergence claim. Input returns are linear scores.',
          artifacts={str(p.relative_to(root)):sha256(p) for p in sorted(out_paths)})
    (root/'config'/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in manifest.items() if k!='artifacts'},indent=2))
    if args.strict and len(failures):raise RuntimeError(f'{len(failures)} incomplete numerical certificates')


def selftest()->None:
    # Finite fractional-tail test, including atom at CVaR quantile.
    assert abs(empirical_cvar(np.arange(4.,dtype=float),.625)-((3+.5*2)/1.5))<1e-12
    assert abs(empirical_cvar(np.array([-1.,1.]),.5)-1.)<1e-12
    beta=.95
    u=np.array([1.]);p=np.array([1.])
    expected=stats.norm.pdf(stats.norm.ppf(beta))/(1-beta)
    assert abs(normal_mixture_cvar(u,p,beta)-expected)<1e-10
    for e in [0.,.025,.2,2.]:
        sc,p,_=scalar_kl_cvar(np.array([.7,1.,2.,4.]),beta,e,tol=2e-5)
        assert sc.kappa_upper+1e-8>=sc.kappa_lower,sc
        assert kl_div(p,np.ones(4)/4)<=e+1e-9
        assert sc.kappa_lower>=0
        if e>=math.log(4): assert abs(sc.kappa_upper-2*expected)<1e-8
    sig=np.array([[2.,.3],[.3,1.]])
    g=np.array([.1,-.4])
    o=simplex_linear_oracle(g,0.,.9)
    assert abs(o.sum()-1)<1e-10 and abs(o[1]-.9)<1e-10
    rng=np.random.default_rng(42)
    mat=rng.normal(size=(50,3))
    pr=solve_portfolio(mat.mean(0),np.cov(mat,rowvar=False),1.5,upper=.8)
    assert pr.feasible and pr.fw_gap<1e-5,pr
    v_lo,v_hi,v_gap=portfolio_optimum_bracket(mat.mean(0),np.cov(mat,rowvar=False),1.5,1.5,pr.weights,0.,.8)
    assert abs((v_hi-v_lo)-v_gap)<1e-10 and v_gap<1e-5
    lp=solve_empirical_cvar_lp(mat,.9,0.,.8)
    assert abs(lp.objective-empirical_cvar(-(mat@lp.weights),.9))<1e-7
    print('SELFTEST PASS: fractional CVaR; normal mixture; KL primal/dual bounds; saturation; portfolio global gap; empirical LP')


def main():
    parser=argparse.ArgumentParser(description=VERSION)
    parser.add_argument('--profile',choices=['smoke','full'],default='smoke')
    parser.add_argument('--output',default='ORIJ_SECTION5_V5_RESULTS')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--rebuild',action='store_true',help='Regenerate figures and tables from existing raw CSVs without simulation')
    parser.add_argument('--external-scales',default='',help='Labelled CSV with dgp, seed, xi columns')
    parser.add_argument('--seeds',type=int,default=None)
    parser.add_argument('--train',type=int,default=None)
    parser.add_argument('--validation',type=int,default=None)
    parser.add_argument('--test',type=int,default=None)
    parser.add_argument('--assets',type=int,default=None)
    parser.add_argument('--M',type=int,default=None)
    parser.add_argument('--M-grid',type=str,default=None)
    parser.add_argument('--epsilon',default='0,0.005,0.01,0.02,0.05,0.1')
    parser.add_argument('--beta',type=float,default=.95)
    parser.add_argument('--max-weight',type=float,default=.35)
    parser.add_argument('--scalar-tol',type=float,default=1e-6)
    parser.add_argument('--portfolio-tol',type=float,default=1e-5)
    parser.add_argument('--starts',type=int,default=4)
    parser.add_argument('--strict',action='store_true')
    parser.add_argument('--checkpoint',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Restart a --checkpoint run with exactly matching protocol')
    parser.add_argument('--no-figures',action='store_true')
    args=parser.parse_args()
    if args.self_test:selftest();return
    if args.rebuild:rebuild_from_raw(Path(args.output).resolve());return
    if args.resume:args.checkpoint=True
    defaults={'smoke':dict(seeds=2,train=350,validation=160,test=1500,assets=8,M=512,M_grid='64,128,256,512'),
              'full':dict(seeds=30,train=800,validation=400,test=5000,assets=12,M=16384,M_grid='128,256,512,1024,2048,4096,8192,16384')}
    for k,v in defaults[args.profile].items():
        if getattr(args,k) is None:setattr(args,k,v)
    args.M_grid=tuple(int(x) for x in args.M_grid.split(','))
    if args.seeds<1 or args.train<10 or args.validation<10 or args.test<10 or not (0<args.beta<1):
        raise ValueError('Invalid experiment sizes or beta')
    if args.assets*args.max_weight<1 or not args.M_grid or max(args.M_grid)>args.M:
        raise ValueError('Invalid portfolio bounds or M grid')
    run(args)

if __name__=='__main__':main()
