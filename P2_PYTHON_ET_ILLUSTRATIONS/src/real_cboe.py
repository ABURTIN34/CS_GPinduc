"""Cboe public EOD sample: SPXW 15:45 ET price-based surface study.

No external API calls. The public sample ZIP is bundled in data/ and the
`cgi_or_historical` variant supplies the index reference value.
"""
from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .surface_utils import implied_vol, projected_process_gp, grid_diagnostics, feasible_blend

SOURCE = Path(__file__).resolve().parents[1] / 'data' / 'cboe_option_eod_sample_2023-08-25.zip'
EXPIRIES = ['2023-09-15','2023-09-29','2023-10-20','2023-11-17',
            '2023-12-15','2024-01-19','2024-03-28','2024-06-28']
QUOTE_DATE = pd.Timestamp('2023-08-25')


def load_quotes():
    with zipfile.ZipFile(SOURCE) as archive:
        name = next(n for n in archive.namelist() if n.endswith('_cgi_or_historical.csv'))
        with archive.open(name) as stream:
            all_quotes = pd.read_csv(stream)
    spxw = all_quotes[(all_quotes.root == 'SPXW') &
                      (all_quotes.expiration.isin(EXPIRIES))].copy()
    spxw['mid'] = (spxw.bid_1545 + spxw.ask_1545)/2
    spxw['spread'] = spxw.ask_1545 - spxw.bid_1545
    spot = float(spxw.active_underlying_price_1545.median())
    return spxw, spot


def parity_forward(quotes, spot):
    rows=[]
    for expiry in EXPIRIES:
        d=quotes[quotes.expiration==expiry]
        valid=(d.bid_1545>0)&(d.ask_1545>d.bid_1545)&(
            d.strike.between(.96*spot,1.04*spot))&(d.spread/d.mid<.15)
        paired=d[valid].pivot(index='strike',columns='option_type',values=['mid','spread']).dropna()
        if len(paired)<10: raise ValueError(f'Insufficient paired quotes for {expiry}')
        strikes=paired.index.to_numpy()
        cp=(paired['mid']['C']-paired['mid']['P']).to_numpy()
        width=(paired['spread']['C']+paired['spread']['P']).to_numpy()
        # numpy.polyfit minimizes sum (weight * residual)^2.
        slope, intercept=np.polyfit(strikes,cp,1,w=1/np.maximum(width,.1))
        D=-slope; F=intercept/D
        T=(pd.Timestamp(expiry)-QUOTE_DATE).days/365.25
        if not (0<D<1.1 and .95*spot<F<1.10*spot):
            raise ValueError(f'Implausible parity curve for {expiry}: {D}, {F}')
        rows.append(dict(expiration=expiry,T=T,D=D,F=F,n_pairs=len(paired),
                         median_abs_parity_error=np.median(abs(cp-(intercept+slope*strikes))),
                         implied_r=-np.log(D)/T))
    return pd.DataFrame(rows)


def observed_surface(quotes, parity, spot):
    d=quotes.merge(parity,on='expiration',validate='many_to_one')
    d['k']=np.log(d.strike/d.F)
    # OTM contracts avoid deep-ITM quotes with poor vega and large relative spread.
    otm=((d.strike>=d.F)&(d.option_type=='C')) | ((d.strike<d.F)&(d.option_type=='P'))
    valid=otm&(d.k.abs()<=.12)&(d.bid_1545>.10)&(d.ask_1545>d.bid_1545)&(
        d.spread/d.mid<=.25)&(d.implied_volatility_1545.between(.05,.60))
    d=d[valid].copy()
    d['iv_from_mid']=[implied_vol('call' if row.option_type=='C' else 'put',
            row.mid, spot, row.strike,row.T,row.implied_r,
            row.implied_r-np.log(row.F/spot)/row.T)
            for row in d.itertuples()]
    d=d[d.iv_from_mid.between(.05,.60)].copy()
    d['w']=d['T']*d.iv_from_mid**2
    return d


def ssvi_theta(k,theta,rho,phi):
    z=phi*np.asarray(k)
    return theta/2*(1+rho*z+np.sqrt((z+rho)**2+1-rho**2))


def split_quotes(surface):
    """Deterministic strike-stratified 80/20 split within each expiry."""
    ordered=surface.sort_values(['expiration','k']).copy()
    rank=ordered.groupby('expiration').cumcount()
    return ordered[rank%5!=0].copy(), ordered[rank%5==0].copy()


def fit_atm_mean(surface, parity):
    """Maturity-only empirical mean; no SVI smile information is used."""
    theta=[]
    for expiry in EXPIRIES:
        d=surface[(surface.expiration==expiry)&(surface.k.abs()<.018)]
        if len(d)<4: raise ValueError(f'Not enough ATM quotes for {expiry}')
        theta.append(float(np.median(d.w)))
    theta=np.maximum.accumulate(theta)
    t=parity['T'].to_numpy()
    def atm(T):
        return np.interp(np.asarray(T),np.r_[0.,t],np.r_[0.,theta])
    return atm,theta.tolist()


def fit_baseline(surface, parity):
    atm,theta=fit_atm_mean(surface,parity)
    def model(k,T,rho,eta):
        th=atm(T)
        phi=eta/np.sqrt(np.maximum(th,1e-12))
        return ssvi_theta(k,th,rho,phi)
    fit=least_squares(lambda p:(model(surface.k,surface['T'],*p)-surface.w)/np.sqrt(surface['T']),
                      x0=[-.45,.7],bounds=([-.95,.01],[-.01,2.]))
    rho,eta=fit.x
    def baseline(k,T): return model(k,T,rho,eta)
    return baseline, dict(rho=float(rho),eta=float(eta),theta=theta)


def fit_sparse_gp(surface, baseline, m=40):
    train,test=split_quotes(surface)
    x=train[['k','T']].to_numpy();y=(train.w-baseline(train.k,train['T'])).to_numpy()
    inducing=np.column_stack([np.tile(np.linspace(-.115,.115,5),8),
                              np.repeat(np.linspace(min(surface['T']),max(surface['T']),8),5)])
    xt=test[['k','T']].to_numpy()
    pred,sd=projected_process_gp(x,y,inducing,xt,noise=.0005)
    test['baseline_w']=baseline(test.k,test['T'])
    test['gp_w']=test.baseline_w+pred
    test['gp_sd_w']=sd
    return train,test,inducing


def checks_on_grid(baseline, surface, train, inducing):
    from .surface_utils import projected_process_gp
    k=np.linspace(-.12,.12,121)
    t=np.linspace(min(surface['T']),max(surface['T']),91)
    kk,tt=np.meshgrid(k,t)
    xy=np.column_stack([kk.ravel(),tt.ravel()])
    x=train[['k','T']].to_numpy();y=(train.w-baseline(train.k,train['T'])).to_numpy()
    mu,_=projected_process_gp(x,y,inducing,xy,noise=.0005)
    base=baseline(kk,tt);candidate=base+mu.reshape(kk.shape)
    projected,alpha=feasible_blend(base,candidate,k,t)
    return dict(base=grid_diagnostics(base,k,t)[0],raw=grid_diagnostics(candidate,k,t)[0],
                blended=grid_diagnostics(projected,k,t)[0],alpha=alpha)
