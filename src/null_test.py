"""Can patterns of apparent redistribution arise without any SOC change?
Synthetic no-change data are generated at the real sampling locations from one persistent field plus year-specific
nuggets (REML variances), then analysed as two independent surveys. The statistics of the centred change maps are
compared with those of the real data processed in the same way (one-sided Monte Carlo p-value)."""
import numpy as np, pandas as pd, pickle, time, sys
from scipy.spatial.distance import cdist
import config as cfg, stmodel
from stmodel import load, fit
from simlib import make_grid, ce_for, joint_condsim, corr_length
import geopandas as gpd
NREAL=100
def indep_pipeline(dd, G, ce, rng, bt):
    p = fit(dd, {'r': 0.0, 'shared_phiU': False}, fe_effect=False,
            starts=[np.array([np.log(.4), np.log(.5), np.log(3000.), np.log(1500.), np.log(1500.), np.log(.2), np.log(.4)]),
                    np.array([np.log(.3), np.log(.4), np.log(3000.), np.log(4000.), np.log(4000.), np.log(.3), np.log(.5)])])
    a, b = joint_condsim(p, p['beta'], dd, G, ce, rng, NREAL, nugget=True)
    D = bt(b) - bt(a); Dc = D - D.mean(axis=1, keepdims=True)
    Pc = (Dc > 0).mean(0); Et = Dc.mean(0)
    return dict(fracP90=np.mean((Pc>=.9)|(Pc<=.1)), fracP80=np.mean((Pc>=.8)|(Pc<=.2)), fracP60=np.mean((Pc>.6)|(Pc<.4)), sdE=Et.std(), corrlen=corr_length(G, Et))
if __name__=='__main__':
    nrep=int(sys.argv[1]); d=load(); A=stmodel.ANAM; bt=A.back
    dom=gpd.read_file(cfg.data('area.gpkg')).union_all(); G=make_grid(dom,400.); ce=ce_for(G,d); rng=np.random.default_rng(7)
    rows=[]; obs=indep_pipeline(d,G,ce,rng,bt); obs['rep']=-1; rows.append(obs); print('observed',obs,flush=True)
    pj=pickle.load(open(cfg.out('fits_f100.pkl'),'rb'))['joint']
    sS2=pj['sS2']; phiS=pj['phiS']; tau=(pj['tau2'][0]+pj['sU2'][0], pj['tau2'][1]+pj['sU2'][1])
    X=d[['X','Y']].values; t=d.t.values
    L=np.linalg.cholesky(sS2*np.exp(-cdist(X,X)/phiS)+1e-9*np.eye(len(d)))
    t0=time.time()
    for k in range(nrep):
        y=L@rng.standard_normal(len(d))+rng.standard_normal(len(d))*np.sqrt(np.where(t==0,tau[0],tau[1]))
        r=indep_pipeline(d.assign(y=y),G,ce,rng,bt); r['rep']=k; rows.append(r)
        if k%10==0: print(k,time.time()-t0,r,flush=True)
    df=pd.DataFrame(rows); df.to_csv(cfg.out('null_test.csv'),index=False); print('null params',sS2,phiS,tau)
    o=df[df.rep==-1].iloc[0]; n=df[df.rep>=0]
    for c in ['fracP80','fracP60','sdE','corrlen']:
        print(f"{c}: observed {o[c]:.3f}, null median {n[c].median():.3f}, 5th-95th {n[c].quantile(.05):.3f}-{n[c].quantile(.95):.3f}, p = {(1+(n[c]>=o[c]).sum())/(1+len(n)):.2f}")
