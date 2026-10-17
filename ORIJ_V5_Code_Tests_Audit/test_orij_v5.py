"""Independent regression tests for ORIJ V5 computational identities.
Run: python -m pytest -q test_orij_v5.py
"""
import math
import numpy as np
from scipy import optimize, stats
import orij_section5_v5_auditable as v5


def test_fractional_empirical_cvar():
    loss=np.array([0.,1.,2.,3.])
    assert abs(v5.empirical_cvar(loss,.625)-(3+.5*2)/1.5)<1e-13


def test_conditional_excess_limit_and_gradient():
    for a in [-2.,0.,2.]:
        g,der=v5.gaussian_excess(a,np.array([0.,.1,1.,4.]))
        assert np.all(g>=0)
        assert np.all((der>=-1)&(der<=0))
        assert abs(g[0]-max(-a,0))<1e-12
    h=1e-5
    for a in [-1.3,.3,1.9]:
        g1,_=v5.gaussian_excess(a+h,np.array([.1,1.,4.]))
        g2,_=v5.gaussian_excess(a-h,np.array([.1,1.,4.]))
        _,der=v5.gaussian_excess(a,np.array([.1,1.,4.]))
        assert np.max(np.abs((g1-g2)/(2*h)-der))<2e-8


def test_independent_primal_KL_slsqp():
    # An independent finite-dimensional constrained primal check.
    xi=np.array([.7,1.3,2.5,5.])
    w=np.ones(len(xi))/len(xi)
    radius=.23
    beta=.95
    sol,p,_=v5.scalar_kl_cvar(xi,beta,radius,starts=6,tol=1e-6)
    def objective(p):return -v5.normal_mixture_cvar(xi,p/p.sum(),beta)
    res=optimize.minimize(objective,w,method='SLSQP',
          bounds=[(1e-12,1.)]*len(xi),
          constraints=[{'type':'eq','fun':lambda x: x.sum()-1},
                       {'type':'ineq','fun':lambda x: radius-v5.kl_div(x/x.sum(),w)}],
          options={'maxiter':200,'ftol':1e-12})
    assert res.success,res.message
    value=-res.fun
    assert value <= sol.kappa_upper+1e-7
    assert value >= sol.kappa_lower-1e-5
    assert sol.certificate_gap <1e-5


def test_portfolio_global_lower_bound():
    d=5
    rng=np.random.default_rng(20)
    a=rng.normal(size=(d,d))
    cov=a@a.T/d+np.eye(d)*.3
    mu=rng.normal(size=d)*.004
    lo,hi=1.2,1.20001
    x=v5.solve_portfolio(mu,cov,hi,upper=.5).weights
    global_lo,global_hi,gap=v5.portfolio_optimum_bracket(mu,cov,lo,hi,x,0.,.5)
    assert gap>=0 and global_hi>=global_lo
    true_approx=v5.solve_portfolio(mu,cov,(hi+lo)/2,upper=.5)
    assert global_lo-1e-8<=true_approx.objective<=global_hi+1e-8


def test_radius_monotonicity_and_saturation():
    xi=np.array([.5,1.,1.,2.5,5.])
    eps=[0.,.03,.1,.3,.8,2.]
    results=[v5.scalar_kl_cvar(xi,.95,e)[0] for e in eps]
    for a,b in zip(results,results[1:]):
        assert a.kappa_lower <= b.kappa_upper+1e-8
    z=stats.norm.ppf(.95)
    assert abs(results[-1].kappa_upper-math.sqrt(5.)*stats.norm.pdf(z)/.05)<1e-9


def test_empirical_cvar_lp():
    rng=np.random.default_rng(101)
    y=rng.normal(size=(61,4))
    p=v5.solve_empirical_cvar_lp(y,.95,0.,.65)
    assert p.feasible
    assert abs(p.objective-v5.empirical_cvar(-y@p.weights,.95))<1e-8
