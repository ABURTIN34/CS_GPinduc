"""Reproducible Cboe single-snapshot interpolation and executable-spread diagnostics.

Timing excludes CSV loading, parity estimation, IV inversion, graphics and
finite-grid validation. Kernel hyperparameters and inducing sites are fixed.
"""
from __future__ import annotations

from time import perf_counter
import platform

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from threadpoolctl import threadpool_limits

from .real_cboe import load_quotes, parity_forward, observed_surface, split_quotes, fit_atm_mean, fit_baseline
from .surface_utils import rbf, black_scholes, grid_diagnostics, feasible_blend

NOISE = .0005


def inducing_sites(surface):
    return np.column_stack([np.tile(np.linspace(-.115,.115,5),8),
                            np.repeat(np.linspace(surface['T'].min(),surface['T'].max(),8),5)])


def fit_exact(x,y):
    cov=rbf(x,x)+(NOISE**2+1e-12)*np.eye(len(x))
    chol=cho_factor(cov,lower=True,check_finite=False)
    weights=cho_solve(chol,y,check_finite=False)
    return lambda at: rbf(np.atleast_2d(at),x)@weights


def fit_inducing(x,y,sites):
    lm=np.linalg.cholesky(rbf(sites,sites)+1e-10*np.eye(len(sites)))
    feature=solve_triangular(lm,rbf(sites,x),lower=True,check_finite=False).T
    chol=cho_factor(np.eye(len(sites))+feature.T@feature/NOISE**2,
                   lower=True,check_finite=False)
    weights=cho_solve(chol,feature.T@y/NOISE**2,check_finite=False)
    return lambda at: solve_triangular(lm,rbf(sites,np.atleast_2d(at)),
                                        lower=True,check_finite=False).T@weights


def median_time(task,repeats=3):
    # One warm-up followed by identical solves; time the whole task function.
    task()
    ticks=[]
    for _ in range(repeats):
        t=perf_counter();task();ticks.append((perf_counter()-t)*1000)
    return float(np.median(ticks))


def option_prices(test,w,spot):
    sigma=np.sqrt(np.maximum(w,1e-14)/test['T'].to_numpy())
    out=np.empty(len(test))
    typ=test.option_type.to_numpy()
    strike=test.strike.to_numpy();T=test['T'].to_numpy()
    rate=test.implied_r.to_numpy()
    carry=rate-np.log(test.F.to_numpy()/spot)/T
    for label,kind in [('C','call'),('P','put')]:
        mask=typ==label
        out[mask]=black_scholes(kind,spot,strike[mask],T[mask],
                                rate[mask],carry[mask],sigma[mask])
    return out


def package_screens(quotes,parity):
    """Ask/bid packages with statewise nonnegative payoffs; candidate counts only."""
    d=quotes.merge(parity[['expiration','D','F']],on='expiration')
    d=d[(d.option_type=='C')&(d.bid_1545>0)&
        (d.ask_1545>d.bid_1545)&(d.spread/d.mid<=.25)&
        (np.abs(np.log(d.strike/d.F))<=.12)]
    low=high=bfly=vertical=triples=0
    for _,s in d.groupby('expiration'):
        s=s.sort_values('strike');K=s.strike.to_numpy()
        bid=s.bid_1545.to_numpy();ask=s.ask_1545.to_numpy()
        discount=float(s.D.iloc[0]);n=len(s)
        if n<3:continue
        # Buy lower-strike call at ask, sell higher-strike call at bid.
        low+=int(np.sum(ask[:-1]-bid[1:]<0))
        # Sell vertical at bids, buy discount bond paying strike difference.
        high+=int(np.sum(bid[:-1]-ask[1:]>discount*np.diff(K)))
        vertical+=n-1
        lam=(K[2:]-K[1:-1])/(K[2:]-K[:-2])
        # Long convex outer payoff, short central payoff, ask/ask/bid.
        cost=lam*ask[:-2]+(1-lam)*ask[2:]-bid[1:-1]
        bfly+=int(np.sum(cost<0));triples+=n-2
    return dict(vertical_pairs=vertical,vertical_negative_cost=low,
                vertical_above_maximum=high,butterfly_triples=triples,
                butterfly_negative_cost=bfly)


def run_benchmark(repeats=5):
    # Control BLAS thread-launch overhead for these modest matrices.
    with threadpool_limits(limits=1,user_api='blas'):
        return _run_benchmark(repeats)


def _run_benchmark(repeats):
    quotes,spot=load_quotes();parity=parity_forward(quotes,spot)
    surface=observed_surface(quotes,parity,spot)
    train,test=split_quotes(surface)
    atm_ms=median_time(lambda:fit_atm_mean(train,parity),repeats)
    atm,atm_theta=fit_atm_mean(train,parity)
    base_ms=median_time(lambda:fit_baseline(train,parity),repeats)
    baseline,params=fit_baseline(train,parity)
    x=train[['k','T']].to_numpy();xt=test[['k','T']].to_numpy()
    y=(train.w-baseline(train.k,train['T'])).to_numpy()
    sites=inducing_sites(surface)
    direct_y=(train.w-atm(train['T'])).to_numpy()
    direct_ms=median_time(lambda:fit_inducing(x,direct_y,sites),repeats)
    sparse_ms=median_time(lambda:fit_inducing(x,y,sites),repeats)
    exact_ms=median_time(lambda:fit_exact(x,y),repeats)
    sparse=fit_inducing(x,y,sites);exact=fit_exact(x,y)
    direct=fit_inducing(x,direct_y,sites)
    models={'SSVI':lambda z:baseline(z[:,0],z[:,1]),
            'GP only (ATM mean, 40 IP)':lambda z:atm(z[:,1])+direct(z),
            'SSVI + 40 inducing GP':lambda z:baseline(z[:,0],z[:,1])+sparse(z),
            'SSVI + exact GP':lambda z:baseline(z[:,0],z[:,1])+exact(z)}
    fit_ms={'SSVI':base_ms,'GP only (ATM mean, 40 IP)':atm_ms+direct_ms,
            'SSVI + 40 inducing GP':base_ms+sparse_ms,
            'SSVI + exact GP':base_ms+exact_ms}
    result=[];predictions={}
    for name,model in models.items():
        query_ms=median_time(lambda:model(xt),repeats)
        w=model(xt);predictions[name]=w
        iv=np.sqrt(np.maximum(w,1e-14)/test['T'].to_numpy())
        price=option_prices(test,w,spot)
        result.append(dict(model=name,fit_ms=fit_ms[name],query_207_ms=query_ms,
            iv_rmse_bps=float(np.sqrt(np.mean((10000*(iv-test.iv_from_mid))**2))),
            price_mae=float(np.mean(abs(price-test.mid))),
            within_bidask_pct=float(100*np.mean((price>=test.bid_1545)&(price<=test.ask_1545))),
            outside_bidask=int(np.sum((price<test.bid_1545)|(price>test.ask_1545)))))
    rows=[]
    for lo,hi,label in [(0,.03,'ATM |k| < 0.03'),(.03,.08,'0.03–0.08'),(.08,.121,'Wing 0.08–0.12')]:
        take=(test.k.abs()>=lo)&(test.k.abs()<hi)
        for name,w in predictions.items():
            iv=np.sqrt(np.maximum(w[take.to_numpy()],1e-14)/test.loc[take,'T'].to_numpy())
            rows.append(dict(bucket=label,model=name,n=int(take.sum()),
                iv_rmse_bps=float(np.sqrt(np.mean((10000*(iv-test.loc[take,'iv_from_mid'].to_numpy()))**2)))))
    k=np.linspace(-.12,.12,121);t=np.linspace(surface['T'].min(),surface['T'].max(),91)
    kk,tt=np.meshgrid(k,t);grid=np.column_stack([kk.ravel(),tt.ravel()])
    grids={name:model(grid).reshape(kk.shape) for name,model in models.items()}
    checks={name:grid_diagnostics(w,k,t)[0] for name,w in grids.items()}
    blend,alpha=feasible_blend(grids['SSVI'],grids['SSVI + 40 inducing GP'],k,t)
    checks['finite-grid blend']=grid_diagnostics(blend,k,t)[0]
    return dict(metrics=pd.DataFrame(result),buckets=pd.DataFrame(rows),
                checks=checks,blend_alpha=alpha,packages=package_screens(quotes,parity),
                quotes=quotes,surface=surface,train=train,test=test,spot=spot,parity=parity,
                baseline=baseline,parameters=params,atm_mean=atm,atm_theta=atm_theta,
                predictions=predictions,grids=grids,
                k=k,t=t,system=platform.platform(),repeats=repeats,
                blas_threads=1,median_test_spread=float(test.spread.median()))
