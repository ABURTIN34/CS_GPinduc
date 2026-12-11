"""Reproducible European option and synthetic surface calculations.

Rates and dividend yields are deterministic and constant in the examples.
All diagnostic arbitrage tests are numerical tests on a finite grid only.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.stats import norm


def black_scholes(kind, spot, strike, maturity, rate, dividend, sigma):
    """European call/put, with exact zero-volatility and zero-maturity limits."""
    spot, strike, maturity, sigma = np.broadcast_arrays(spot, strike, maturity, sigma)
    if np.any(spot <= 0) or np.any(strike <= 0) or np.any(maturity < 0) or np.any(sigma < 0):
        raise ValueError('Require S,K>0 and T,sigma>=0')
    disc = np.exp(-rate * maturity)
    forward = spot * np.exp((rate - dividend) * maturity)
    intrinsic = disc * np.maximum(forward - strike, 0) if kind == 'call' else disc * np.maximum(strike - forward, 0)
    out = np.array(intrinsic, dtype=float, copy=True)
    active = (maturity > 0) & (sigma > 0)
    if np.any(active):
        v = sigma[active] * np.sqrt(maturity[active])
        d1 = np.log(forward[active] / strike[active]) / v + 0.5 * v
        d2 = d1 - v
        if kind == 'call':
            out[active] = disc[active] * (forward[active] * norm.cdf(d1) - strike[active] * norm.cdf(d2))
        elif kind == 'put':
            out[active] = disc[active] * (strike[active] * norm.cdf(-d2) - forward[active] * norm.cdf(-d1))
        else:
            raise ValueError("kind must be 'call' or 'put'")
    return out.item() if out.ndim == 0 else out


def bounds(kind, spot, strike, maturity, rate, dividend):
    disc = np.exp(-rate * maturity)
    forward = spot * np.exp((rate - dividend) * maturity)
    if kind == 'call':
        return disc * max(forward - strike, 0), disc * forward
    if kind == 'put':
        return disc * max(strike - forward, 0), disc * strike
    raise ValueError(kind)


def implied_vol(kind, price, spot, strike, maturity, rate, dividend, tol=1e-12):
    """Bisection on total standard deviation; return inf only at the unattained upper limit."""
    if maturity <= 0: raise ValueError('Implied volatility is not identified at T=0')
    lower, upper = bounds(kind, spot, strike, maturity, rate, dividend)
    if not lower - tol <= price <= upper + tol: raise ValueError('Price outside no-arbitrage range')
    if price <= lower + tol: return 0.0
    if price >= upper - tol: return np.inf
    lo, hi = 0.0, 0.5
    while black_scholes(kind, spot, strike, maturity, rate, dividend, hi) < price:
        hi *= 2
        if hi > 1e5: raise ArithmeticError('Failed to bracket implied volatility')
    for _ in range(100):
        mid = (lo + hi) / 2
        if black_scholes(kind, spot, strike, maturity, rate, dividend, mid) < price: lo = mid
        else: hi = mid
        if hi - lo <= tol * max(1., mid): break
    return (lo + hi) / 2


def ssvi(k, maturity, sigma_atm=0.22, rho=-0.45, phi=1.6):
    """An illustrative SSVI surface; parameters chosen for a finite T domain."""
    theta = sigma_atm**2 * np.asarray(maturity)
    z = phi * np.asarray(k)
    return theta / 2 * (1 + rho * z + np.sqrt((z + rho)**2 + 1 - rho**2))


def grid_diagnostics(w, k, maturity):
    """Minimum total variance, calendar slope, and butterfly density factor on a grid."""
    w = np.asarray(w)
    w_t = np.gradient(w, maturity, axis=0, edge_order=2)
    w_k = np.gradient(w, k, axis=1, edge_order=2)
    w_kk = np.gradient(w_k, k, axis=1, edge_order=2)
    kk = np.asarray(k)[None, :]
    safe = np.maximum(w, 1e-14)
    g = (1 - kk * w_k / (2*safe))**2 - (w_k**2/4) * (1/safe + 1/4) + w_kk/2
    # Edges have lower finite-difference accuracy; test all nodes and report them.
    return dict(min_w=float(w.min()), min_calendar=float(w_t.min()), min_g=float(g.min())), g


def rbf(x, z, amplitude=0.0025, length_k=0.26, length_t=0.52):
    x = np.atleast_2d(x); z = np.atleast_2d(z)
    dk = (x[:, None, 0] - z[None, :, 0])/length_k
    dt = (x[:, None, 1] - z[None, :, 1])/length_t
    return amplitude**2 * np.exp(-0.5 * (dk**2 + dt**2))


def exact_gp(x, y, xstar, noise=0.0004):
    kxx = rbf(x,x) + (noise**2 + 1e-12)*np.eye(len(x))
    chol = cho_factor(kxx, lower=True, check_finite=False)
    mean = rbf(xstar,x) @ cho_solve(chol,y,check_finite=False)
    v = solve_triangular(chol[0], rbf(x,xstar),lower=True,check_finite=False)
    sd = np.sqrt(np.maximum(0.,0.0025**2 - np.sum(v*v,axis=0)))
    return mean, sd


def projected_process_gp(x,y,z,xstar,noise=0.0004):
    """Low-rank inducing-feature GP (SoR/Nystrom), NOT a variational GP."""
    mm = rbf(z,z) + 1e-10*np.eye(len(z))
    lm = np.linalg.cholesky(mm)
    feature = solve_triangular(lm, rbf(z,x),lower=True,check_finite=False).T
    star = solve_triangular(lm, rbf(z,xstar),lower=True,check_finite=False).T
    a = np.eye(len(z)) + feature.T@feature/noise**2
    cf = cho_factor(a,lower=True,check_finite=False)
    weights = cho_solve(cf,feature.T@y/noise**2,check_finite=False)
    mean = star@weights
    sd = np.sqrt(np.maximum(0.,np.sum(star*cho_solve(cf,star.T,check_finite=False).T,axis=1)))
    return mean, sd


def feasible_blend(base, candidate, k, maturity, margin=1e-8):
    """Largest alpha on a finite search grid that passes finite-grid checks.

    This has no continuous-domain arbitrage guarantee; the baseline must be feasible.
    """
    accepted = 0.0
    for a in np.linspace(0,1,101):
        checks,_ = grid_diagnostics(base+a*(candidate-base),k,maturity)
        if min(checks.values()) >= -margin: accepted=float(a)
    return base+accepted*(candidate-base), accepted
