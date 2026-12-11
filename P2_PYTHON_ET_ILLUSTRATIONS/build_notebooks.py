"""Build and execute the two self-contained illustration notebooks.

Run from the project root: python build_notebooks.py
"""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent

def build(name, cells):
    nb = nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(c) if typ=='md' else nbf.v4.new_code_cell(c) for typ,c in cells])
    nb.metadata.kernelspec = dict(display_name='Python 3', language='python', name='python3')
    path=ROOT/'notebooks'/name
    nbf.write(nb,path)
    env={'__name__':'__main__'}
    import os
    old=os.getcwd(); os.chdir(ROOT)
    try:
        for cell in nb.cells:
            if cell.cell_type=='code': exec(cell.source,env)
    finally: os.chdir(old)
    print('Built',path.name)

COMMON='''import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from src.surface_utils import (black_scholes, bounds, implied_vol, ssvi,
    grid_diagnostics, exact_gp, projected_process_gp, feasible_blend)
Path('figures').mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi':150,'savefig.dpi':180,'font.size':10,
                     'font.family':'DejaVu Sans','figure.facecolor':'white',
                     'axes.facecolor':'white','axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'axes.grid':True,
                     'axes.axisbelow':True,'grid.color':'#e5ecf6',
                     'grid.linewidth':0.8,'text.color':'#2a3f5f',
                     'axes.labelcolor':'#2a3f5f','axes.titlecolor':'#2a3f5f',
                     'xtick.color':'#2a3f5f','ytick.color':'#2a3f5f'})'''

ONE=[
('md','''# From Black--Scholes prices to implied volatility and static arbitrage

Synthetic illustrations only. Run from the project root. Figures are saved in `figures/`. The forward is $F_T=S_0e^{(r-q)T}$ and the discount factor is $D_T=e^{-rT}$.'''),
('code',COMMON),
('code','''S0,K,T,r,q=100.,105.,1.,0.03,0.01
sig=np.linspace(0,1.5,301)
fig,ax=plt.subplots(figsize=(7.2,4.2))
for kind,col in [('call','#636EFA'),('put','#EF553B')]:
    value=black_scholes(kind,S0,K,T,r,q,sig)
    lower,upper=bounds(kind,S0,K,T,r,q)
    ax.plot(sig,value,color=col,label=f'{kind.title()} price')
    ax.axhline(upper,color=col,ls=':',alpha=.5,label=f'{kind.title()} upper limit')
    test=black_scholes(kind,S0,K,T,r,q,.25)
    recovered=implied_vol(kind,test,S0,K,T,r,q)
    assert abs(recovered-.25)<1e-9
    assert lower<=test<upper
ax.set(xlabel='Volatility $\\sigma$',ylabel='Option price',title='Strictly increasing price--volatility maps')
ax.legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig('figures/01_price_to_volatility.png');plt.close(fig)
print('Call and put inversion test passed.')'''),
('code','''k=np.linspace(-1.1,1.1,161); maturities=np.linspace(.08,2.0,70)
KK,TT=np.meshgrid(k,maturities)
w=ssvi(KK,TT)
print('Baseline grid diagnostics:',grid_diagnostics(w,k,maturities)[0])'''),
('code','''# Perturbations isolate calendar and butterfly failures on a synthetic domain.
base=w.copy()
calendar_bad=base-.02*np.exp(-((TT-1.15)/.18)**2)*np.exp(-(KK/.38)**2)
butterfly_bad=base+.025*np.exp(-(KK/.085)**2)*np.exp(-((TT-1.1)/.6)**2)
fig,axes=plt.subplots(1,2,figsize=(10.4,3.8))
for ax,data,title in [(axes[0],calendar_bad,'Calendar perturbation'),(axes[1],butterfly_bad,'Butterfly perturbation')]:
    vals,g=grid_diagnostics(data,k,maturities)
    metric=np.gradient(data,maturities,axis=0,edge_order=2) if 'Calendar' in title else g
    pcm=ax.contourf(k,maturities,metric,levels=30,cmap='RdBu_r')
    ax.contour(k,maturities,metric,levels=[0],colors='black',linewidths=.8)
    ax.set(xlabel='Forward log-moneyness',ylabel='Maturity (years)',title=title)
    print(title,vals)
    fig.colorbar(pcm,ax=ax)
fig.tight_layout();fig.savefig('figures/03_static_arbitrage_diagnostics.png');plt.close(fig)''')]

TWO=[
('md','''# Residual GP and inducing-point approximation

Synthetic quotes are fitted in total variance. The low-rank approximation is a projected-process/Nyström GP, **not** a variational inducing-point GP. The finite-grid feasibility check is not a continuous-domain arbitrage proof.'''),
('code',COMMON),
('code','''rng=np.random.default_rng(17)
k=np.linspace(-.9,.9,121); maturities=np.linspace(.12,1.8,56)
KK,TT=np.meshgrid(k,maturities); grid=np.column_stack([KK.ravel(),TT.ravel()])
base=ssvi(KK,TT,sigma_atm=.22,rho=-.40,phi=1.4)
true=ssvi(KK,TT,sigma_atm=.225,rho=-.47,phi=1.8)
ii=rng.choice(len(grid),size=180,replace=False)
x=grid[ii]; noise=0.0004
y=true.ravel()[ii]-base.ravel()[ii]+rng.normal(0,noise,len(ii))
z=np.column_stack([np.repeat(np.linspace(-.85,.85,6),4),np.tile(np.linspace(.15,1.75,4),6)])
exact,exact_sd=exact_gp(x,y,grid,noise)
sparse,sparse_sd=projected_process_gp(x,y,z,grid,noise)
candidate=base+sparse.reshape(base.shape)
projected,alpha=feasible_blend(base,candidate,k,maturities)
print('Exact residual RMSE:',np.sqrt(np.mean((base.ravel()+exact-true.ravel())**2)))
print('Sparse residual RMSE:',np.sqrt(np.mean((candidate-true)**2)))
print('Feasibility blend alpha:',alpha)
print('Candidate checks:',grid_diagnostics(candidate,k,maturities)[0])
print('Blended checks:',grid_diagnostics(projected,k,maturities)[0])'''),
('code','''fig,axes=plt.subplots(1,2,figsize=(10.2,4))
v=max(abs(candidate-true).max(),abs(base+exact.reshape(base.shape)-true).max())
for ax,data,title in [(axes[0],candidate-true,'Sparse GP total-variance error'),
                      (axes[1],base+exact.reshape(base.shape)-true,'Exact GP total-variance error')]:
    pcm=ax.contourf(k,maturities,data,levels=np.linspace(-v,v,31),cmap='RdBu_r',extend='both')
    ax.scatter(x[:,0],x[:,1],s=2,c='black',alpha=.35)
    ax.set(xlabel='Forward log-moneyness',ylabel='Maturity (years)',title=title)
fig.subplots_adjust(left=.07,right=.86,bottom=.14,top=.88,wspace=.24)
cax=fig.add_axes([.89,.19,.015,.65])
fig.colorbar(pcm,cax=cax,label='Total variance error')
fig.savefig('figures/04_sparse_gp_interpolation.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4))
row=np.argmin(abs(maturities-1.0))
ax.plot(k,true[row],color='black',lw=2,label='Synthetic truth')
ax.plot(k,base[row],color='gray',ls='--',label='SSVI baseline')
ax.plot(k,projected[row],color='#636EFA',label='Sparse GP with finite-grid check')
ax.fill_between(k,base[row]+sparse.reshape(base.shape)[row]-2*sparse_sd.reshape(base.shape)[row],
                base[row]+sparse.reshape(base.shape)[row]+2*sparse_sd.reshape(base.shape)[row],
                color='#636EFA',alpha=.16,label='Low-rank model ±2 posterior SD')
ax.scatter(z[:,0],np.interp(z[:,0],k,true[row]),marker='|',color='#00CC96',label='Inducing locations (k)')
ax.set(xlabel='Forward log-moneyness',ylabel='Total variance',title='Illustrative one-year slice')
ax.legend(fontsize=7);fig.tight_layout();fig.savefig('figures/05_inducing_points.png');plt.close(fig)'''),
('code','''# An illustrative quote calculation, not an executable trading recommendation.
S0,K,T,r,q=100.,100.,.75,.025,.01
k0=np.log(K/(S0*np.exp((r-q)*T)))
selected=projected[np.argmin(abs(maturities-T)),np.argmin(abs(k-k0))]
sigma=np.sqrt(selected/T)
call=black_scholes('call',S0,K,T,r,q,sigma)
put=black_scholes('put',S0,K,T,r,q,sigma)
assert abs(call-put-(S0*np.exp(-q*T)-K*np.exp(-r*T)))<1e-9
print(f'Illustrative mid: call {call:.4f}, put {put:.4f}, implied vol {sigma:.4%}')''')]

TWO += [('code','''# Three-dimensional view after SSVI and GP have been defined in the report.
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
fig=plt.figure(figsize=(10.8,4.8))
for i,data,title in [(1,base,'SSVI baseline'),(2,projected,'Sparse GP correction')]:
    ax=fig.add_subplot(1,2,i,projection='3d')
    vol=100*np.sqrt(np.maximum(data,0)/TT)
    ax.plot_surface(KK[::2,::2],TT[::2,::2],vol[::2,::2],
                    cmap='viridis',linewidth=0,alpha=.96)
    ax.view_init(elev=24,azim=-68)
    ax.set(xlabel='Log-moneyness k',ylabel='Maturity T (years)',
           zlabel='Implied vol (%)',title=title,zlim=(18,34))
    ax.tick_params(labelsize=7)
fig.suptitle('Synthetic surfaces | same strikes and maturities',y=.99)
fig.subplots_adjust(left=.01,right=.98,bottom=.01,top=.87,wspace=.03)
fig.savefig('figures/11_synthetic_surface_3d.png');plt.close(fig)''')]

if __name__=='__main__':
    build('01_black_scholes_and_arbitrage.ipynb',ONE)
    build('02_sparse_gp_surface.ipynb',TWO)
