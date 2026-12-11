"""Build and execute the empirical Cboe notebook from the bundled public sample."""
from build_notebooks import build, COMMON

CELLS = [
('md', '''# Historical SPXW option quotes: an empirical volatility surface

Official public Cboe Option EOD Summary **demonstration sample**, 25 August 2023, 15:45 ET. The bundled sample may contain only a subset of the actual market. SPXW contracts are European-style and PM-settled. Eight selected expiries and out-of-the-money calls/puts are used. This is a historical single snapshot, not a live feed. Work from the project root.'''),
('code', COMMON + '''\nimport pandas as pd
from src.real_cboe import load_quotes, parity_forward, observed_surface, split_quotes, fit_baseline, fit_sparse_gp, checks_on_grid
'''),
('code', '''quotes,spot=load_quotes()
parity=parity_forward(quotes,spot)
print(f'Spot reference: {spot:.3f}; selected raw SPXW rows: {len(quotes)}')
print(parity[['expiration','n_pairs','D','F','median_abs_parity_error']].round(4).to_string(index=False))
assert parity['D'].between(.9,1.01).all()
fig,axes=plt.subplots(1,2,figsize=(10.5,3.8))
for expiry,color in zip(parity.expiration.iloc[[0,3,7]],['#636EFA','#EF553B','#AB63FA']):
    d=quotes[quotes.expiration==expiry]
    pair=d.pivot(index='strike',columns='option_type',values='mid').dropna()
    p=parity[parity.expiration==expiry].iloc[0]
    pair=pair[pair.index.to_series().between(.96*spot,1.04*spot)]
    axes[0].scatter(pair.index,pair.C-pair.P,s=8,color=color,alpha=.55)
    axes[0].plot(pair.index,p.D*(p.F-pair.index),color=color,label=expiry)
axes[0].set(xlabel='Strike K',ylabel='Call mid − put mid',title='Near-ATM parity fits');axes[0].legend(fontsize=8)
axes[1].plot(parity['T'],parity.F,'o-',color='#636EFA')
axes[1].set(xlabel='Time to expiry (years)',ylabel='Inferred forward F',title='Forward inferred from call–put mids')
fig.tight_layout();fig.savefig('figures/06_cboe_parity_forward.png');plt.close(fig)'''),
('code', '''surface=observed_surface(quotes,parity,spot)
train,test=split_quotes(surface)
baseline,parameters=fit_baseline(train,parity)  # no holdout quotes enter baseline fit
train,test,inducing=fit_sparse_gp(surface,baseline)
print(f'OTM quotes: {len(surface)}; train: {len(train)}; held out: {len(test)}; inducing points: {len(inducing)}')
print('Baseline parameters:',parameters)
print('Quotes per expiry:',surface.groupby('expiration').size().to_dict())
fig,axes=plt.subplots(2,2,figsize=(10.5,7.0),sharex=True,sharey=True)
for ax,expiry in zip(axes.flat,parity.expiration.iloc[[0,2,4,7]]):
    d=surface[surface.expiration==expiry]
    p=parity[parity.expiration==expiry].iloc[0]
    x=np.linspace(d.k.min(),d.k.max(),200)
    ax.scatter(d.k,d.iv_from_mid*100,s=8,alpha=.42,color='#636EFA',label='Observed OTM mid IV')
    ax.plot(x,np.sqrt(baseline(x,p['T'])/p['T'])*100,color='#FFA15A',lw=1.8,label='Fitted SSVI baseline')
    ax.set(title=expiry,xlabel='Forward log-moneyness k',ylabel='Implied volatility (%)')
axes[0,0].legend(fontsize=8)
fig.suptitle('SPXW, 25 Aug 2023, 15:45 ET',y=.995)
fig.tight_layout();fig.savefig('figures/07_cboe_spxw_smiles.png');plt.close(fig)'''),
('code', '''base_iv=np.sqrt(test.baseline_w/test['T']);gp_iv=np.sqrt(np.maximum(test.gp_w,0)/test['T'])
base_rmse=np.sqrt(np.mean((10000*(base_iv-test.iv_from_mid))**2))
gp_rmse=np.sqrt(np.mean((10000*(gp_iv-test.iv_from_mid))**2))
diag=checks_on_grid(baseline,surface,train,inducing)
print(f'Held-out IV RMSE (vol bps): SSVI={base_rmse:.2f}, SSVI + projected GP={gp_rmse:.2f}')
print('Finite-grid checks (w, calendar slope, butterfly factor):',diag)
fig,axes=plt.subplots(1,2,figsize=(10.5,4.0),sharex=True,sharey=True)
lo,hi=test.iv_from_mid.min()*100,test.iv_from_mid.max()*100
for ax,pred,title,score in [(axes[0],base_iv,'SSVI baseline',base_rmse),
                            (axes[1],gp_iv,'SSVI + sparse GP',gp_rmse)]:
    ax.scatter(test.iv_from_mid*100,pred*100,s=12,alpha=.55,color='#636EFA')
    ax.plot([lo,hi],[lo,hi],color='black',ls='--',lw=1)
    ax.set(xlabel='Held-out mid IV (%)',ylabel='Predicted IV (%)',title=f'{title} | RMSE {score:.1f} vol bps')
fig.suptitle('207 withheld SPXW quotes, 25 Aug 2023, 15:45 ET',y=.995)
fig.tight_layout();fig.savefig('figures/08_cboe_gp_holdout.png');plt.close(fig)'''),
('md', '''The split is strike-stratified within each of eight expiries. Model parameters and GP residual weights use the 80% training subset; 20% of quotes are withheld. The parity-derived forward and discount factors use paired market mids across those expiries, including strikes that may later enter the holdout; this evaluates *surface interpolation conditional on the common parity inputs*, not a fully isolated forecasting experiment. The sparse GP uses fixed kernel and inducing locations without hyperparameter tuning. Price mids can have spread, staleness and sample-selection effects. Positive finite-grid diagnostics do not prove global no-arbitrage, and a midprice difference is not an executable trade.''')
]

CELLS += [
('md', '''## Fair comparison and trading interpretation

The comparison uses the same 810/207 strike-stratified split. Four competitors are SSVI, a GP **without SSVI** using only an ATM term-structure mean, SSVI plus an exact residual GP, and SSVI plus a projected-process residual GP with 40 inducing locations. The GP-only version has no SVI skew prior and learns it from quotes; a zero mean is not required. Kernel, noise and inducing locations are fixed and shared, without separate GP-only tuning. Timings are median of five warmed repeated solves with one BLAS thread, excluding CSV reading, forward estimation, inversion, plots and grid diagnostics. Fit times are total calibration costs; query times refer to a batch of 207 quotes. Hardware and numerical libraries affect the absolute timings.'''),
('code', '''from src.benchmark_real import run_benchmark
from src.surface_utils import grid_diagnostics
benchmark=run_benchmark(repeats=5)
print('Platform:',benchmark['system'],'| BLAS threads:',benchmark['blas_threads'])
print('Median quoted test spread (index points):',benchmark['median_test_spread'])
print(benchmark['metrics'].round(3).to_string(index=False))
print(benchmark['buckets'].round(2).to_string(index=False))
print('Finite-grid diagnostics:',benchmark['checks'])
print('Feasibility blend alpha:',benchmark['blend_alpha'])
print('Bid/ask package screens:',benchmark['packages'])
base=benchmark['grids']['SSVI']; sparse=benchmark['grids']['SSVI + 40 inducing GP']
print('Illustrative 7x residual stress (not a fitted model):',
      grid_diagnostics(base+7*(sparse-base),benchmark['k'],benchmark['t'])[0])'''),
('code', '''from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
KGRID,TGRID=np.meshgrid(benchmark['k'],benchmark['t'])
fig=plt.figure(figsize=(11.0,4.8))
for i,name in enumerate(['SSVI','SSVI + 40 inducing GP'],1):
    ax=fig.add_subplot(1,2,i,projection='3d')
    Z=100*np.sqrt(np.maximum(benchmark['grids'][name],0)/TGRID)
    ax.plot_surface(KGRID[::2,::3],TGRID[::2,::3],Z[::2,::3],
                    cmap='viridis',linewidth=0,antialiased=True,alpha=.95)
    ax.view_init(elev=24,azim=-70)
    ax.set(xlabel='Log-moneyness k',ylabel='Maturity T (years)',
           zlabel='Implied vol (%)',title=name,zlim=(9,26))
    ax.tick_params(labelsize=7)
fig.suptitle('Historical SPXW snapshot | 25 Aug 2023, 15:45 ET',y=.99)
fig.subplots_adjust(left=.01,right=.98,bottom=.01,top=.87,wspace=.03)
fig.savefig('figures/09_cboe_surface_3d.png');plt.close(fig)'''),
('code', '''metrics=benchmark['metrics'];buckets=benchmark['buckets']
fig,axes=plt.subplots(1,3,figsize=(12.0,3.8))
colors=['#FFA15A','#00CC96','#636EFA','#AB63FA']
names=['SSVI','GP only (ATM mean, 40 IP)','SSVI + 40 inducing GP','SSVI + exact GP']
labels=['SSVI','GP only','Hybrid sparse','Hybrid exact']
x=np.arange(3)
for i,name in enumerate(names):
    z=buckets[buckets.model==name].iv_rmse_bps.to_numpy()
    axes[0].bar(x+(i-1.5)*.19,z,width=.18,color=colors[i],label=labels[i])
axes[0].set(xticks=x,xticklabels=['ATM','Mid-skew','Wing'],ylabel='IV RMSE (vol bps)',title='Withheld-strike error')
axes[0].legend(fontsize=7)
ordered=metrics.set_index('model').loc[names]
method_x=np.arange(len(names))
axes[1].bar(method_x-.17,ordered.fit_ms,width=.34,color='#636EFA',label='Fit')
axes[1].bar(method_x+.17,ordered.query_207_ms,width=.34,color='#FFA15A',label='Query 207')
axes[1].set(xticks=method_x,xticklabels=labels,yscale='log',ylabel='Milliseconds (log scale)',title='One-thread wall time')
axes[1].tick_params(axis='x',labelrotation=23)
axes[1].legend(fontsize=7)
axes[2].bar(method_x,ordered.within_bidask_pct,color=colors)
axes[2].set(xticks=method_x,xticklabels=labels,ylim=(0,100),ylabel='Held-out quotes inside bid–ask (%)',
            title='Market spread comparison')
axes[2].tick_params(axis='x',labelrotation=23)
fig.tight_layout();fig.savefig('figures/10_cboe_benchmark.png');plt.close(fig)'''),
('md', '''No calibration hyperparameter optimization, live quote processing, queue positioning or incremental update was timed. Quotes outside the observed bid–ask are model disagreements, **not executable arbitrages**. The single-venue snapshot can be incomplete and multi-leg execution is not atomic. The call vertical/butterfly screen uses observed ask and bid rather than model mids and tests only consecutive retained strikes; fees, changing depth, market impact and margin remain outside this snapshot. An intentionally amplified residual can violate calendar monotonicity despite positive diagnostics for the calibrated models; it is a mathematical stress case, not a fitted quote surface.''')
]

if __name__=='__main__':
    build('03_real_cboe_spxw_surface.ipynb',CELLS)
