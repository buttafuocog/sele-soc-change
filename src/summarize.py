"""Plain-wide change for each recovery factor and for the literature-based mixture of factors."""
import numpy as np, pandas as pd
from scipy.stats import norm
import config as cfg
TAGS={'f100':1.0,'f110':1.1,'f120':1.2,'f132':1.32}
# ln f ~ N(ln 1.25, 0.10^2), split at the midpoints between the simulated factors
m,s=np.log(1.25),0.10; e=np.log([1.05,1.15,1.26]); c=norm.cdf(e,m,s); WTS=np.diff(np.r_[0,c,1])
def load_sc(kind,tag):
    S=np.load(cfg.out(f'sim_{kind}_{tag}.npz')); bt=lambda y: np.interp(y,S['gy'],S['gz'])
    return bt(S['Y98'].astype(float)), bt(S['Y17'].astype(float)), S
def all_scen(kind):
    out={}
    for tag in TAGS: out[tag]=load_sc(kind,tag)[:2]
    if kind=='joint':
        rng=np.random.default_rng(11); pick=rng.choice(4,len(out['f100'][0]),p=WTS); keys=list(TAGS)
        a=np.array([out[keys[p]][0][i] for i,p in enumerate(pick)]); b=np.array([out[keys[p]][1][i] for i,p in enumerate(pick)])
        out['prior']=(a,b)
    return out
if __name__=='__main__':
    rows=[]
    for kind in ['joint','indep']:
        for tag,(a,b) in all_scen(kind).items():
            D=b-a; P=(D>0).mean(0); dm=D.mean(1); Dc=D-dm[:,None]; Pc=(Dc>0).mean(0); ratio=b.mean(1)/a.mean(1)
            rows.append(dict(model=kind,scen=tag,mean98=a.mean(),mean17=b.mean(),ratio=np.median(ratio),r_lo=np.percentile(ratio,2.5),r_hi=np.percentile(ratio,97.5),P_ratio=(ratio>1).mean(),
              dmean=dm.mean(),dlo=np.percentile(dm,2.5),dhi=np.percentile(dm,97.5),medSD=np.median(D.std(0)),
              sd98=np.median(a.std(0)),sd17=np.median(b.std(0)),absdiffsd=np.median(abs(a.std(0)-b.std(0))),
              frac_gt09=(P>.9).mean(),frac_lt01=(P<.1).mean(),frac_06_09=((P>.6)&(P<=.9)).mean(),frac_ind=((P>=.4)&(P<=.6)).mean(),frac_01_04=((P>=.1)&(P<.4)).mean(),
              frac_c80=((Pc>=.8)|(Pc<=.2)).mean()))
    df=pd.DataFrame(rows); df.to_csv(cfg.out('change_summary.csv'),index=False)
    pd.set_option('display.width',260); pd.set_option('display.max_columns',40); print(df.round(3).to_string()); print('weights',WTS.round(3))
