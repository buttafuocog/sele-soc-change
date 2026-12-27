"""Classical comparison of the two surveys: summary statistics, tests, texture, and sensitivity to a recovery factor.
Usage: python eda.py [area|all]   (area = 2017 samples inside the study area only, the default)"""
import numpy as np, pandas as pd, sys
from scipy import stats
from math import comb
import geopandas as gpd
import config as cfg
def data(area_only):
    d=pd.read_csv(cfg.data('texture.csv'),dtype={'ID':str}); d=d[d.subset.fillna(0)==0]
    assert ((d[['sand','silt','clay']].sum(axis=1)-100).abs()<1).all(), 'texture fractions do not sum to 100: check the column order'
    a,b=d[d.survey==1998],d[d.survey==2017]
    if area_only:
        ar=gpd.read_file(cfg.data('area.gpkg')).union_all()
        b=b[gpd.GeoSeries(gpd.points_from_xy(b.X,b.Y)).within(ar).values]
    return a.reset_index(drop=True),b.reset_index(drop=True)
def moses(c,e,h=6):
    m,n=len(c),len(e); allv=np.r_[c,e]; r=stats.rankdata(allv); rc=np.sort(r[:m])[h:m-h]
    s=int(np.ceil(rc[-1]-rc[0]+1)); tot=comb(m+n,m)
    p=sum(comb(i+m-2*h-2,i)*comb(n+2*h+1-i,n-i) for i in range(0,s-m+2*h+1))/tot
    return s,p
def runs(a,b):
    v=np.r_[a,b]; g=np.r_[np.zeros(len(a)),np.ones(len(b))]
    out=[]
    for tie in (0,1):  # ties: group order favouring min / max runs
        o=np.lexsort((g if tie==0 else -g, v)); s=g[o]
        R=1+np.sum(s[1:]!=s[:-1]); n1,n2=len(a),len(b); N=n1+n2
        mu=2*n1*n2/N+1; var=2*n1*n2*(2*n1*n2-N)/(N**2*(N-1)); z=(R-mu+0.5)/np.sqrt(var)
        out.append((R,stats.norm.cdf(z)))
    return out
def summary(x):
    return dict(n=len(x),min=x.min(),q1=np.percentile(x,25),median=np.median(x),mean=x.mean(),q3=np.percentile(x,75),max=x.max(),sd=x.std(ddof=0),cv=100*x.std(ddof=0)/x.mean(),skew=stats.skew(x),kurt=stats.kurtosis(x,fisher=False))
def run(area_only):
    a,b=data(area_only); x,y=a.soc.values,b.soc.values
    R={}
    R['summary']=pd.DataFrame({f'{t}_{v}':summary(d[v].values) for t,d in [('1998',a),('2017',b)] for v in ['soc','sand','silt','clay']})
    lev=stats.levene(x,y,center='mean'); w=stats.ttest_ind(y,x,equal_var=False); st=stats.ttest_ind(y,x)
    n1,n2=len(x),len(y); s1,s2=x.std(ddof=1),y.std(ddof=1); diff=y.mean()-x.mean()
    se=np.sqrt(s1**2/n1+s2**2/n2); dfw=(s1**2/n1+s2**2/n2)**2/((s1**2/n1)**2/(n1-1)+(s2**2/n2)**2/(n2-1)); tq=stats.t.ppf(.975,dfw)
    sp=np.sqrt(((n1-1)*s1**2+(n2-1)*s2**2)/(n1+n2-2)); d=diff/sp; J=1-3/(4*(n1+n2)-9); g=d*J; glass=diff/s1
    sed=np.sqrt((n1+n2)/(n1*n2)+d**2/(2*(n1+n2)))
    mw=stats.mannwhitneyu(y,x,alternative='two-sided',method='asymptotic'); U=mw.statistic; A=U/(n1*n2)
    rk=stats.rankdata(np.r_[x,y]); 
    mu=n1*n2/2; _,cnt=np.unique(np.r_[x,y],return_counts=True); N=n1+n2
    sig=np.sqrt(n1*n2/12*((N+1)-np.sum(cnt**3-cnt)/(N*(N-1)))); z=(U-mu)/sig
    ks=stats.ks_2samp(x,y,method='exact' if N<300 else 'asymp')
    ms=moses(x,y,6); rr=runs(x,y)
    R['tests']=dict(levene_F=lev.statistic,levene_p=lev.pvalue,student_t=st.statistic,student_p=st.pvalue,welch_t=w.statistic,welch_df=dfw,welch_p=w.pvalue,diff=diff,ci_lo=diff-tq*se,ci_hi=diff+tq*se,
        cohen_d=d,d_lo=d-1.96*sed,d_hi=d+1.96*sed,hedges_g=g,glass=glass,mean_rank98=rk[:n1].mean(),mean_rank17=rk[n1:].mean(),
        U_SPSS=n1*n2-U,Z=-abs(z),mw_p=mw.pvalue,A=A,r_rb=2*A-1,r=abs(z)/np.sqrt(N),ks_D=ks.statistic,ks_p=ks.pvalue,moses_span=ms[0],moses_p=ms[1],
        runs_min=rr[0],runs_max=rr[1],mean_ratio=y.mean()/x.mean(),cv98=s1/x.mean(),cv17=s2/y.mean())
    tex={}
    for v in ['sand','silt','clay']:
        tex[v]=dict(mw_p=stats.mannwhitneyu(a[v],b[v]).pvalue,ks_D=stats.ks_2samp(a[v],b[v]).statistic,ks_p=stats.ks_2samp(a[v],b[v]).pvalue,
          r98=stats.pearsonr(a.soc,a[v])[0],p98=stats.pearsonr(a.soc,a[v])[1],r17=stats.pearsonr(b.soc,b[v])[0],p17=stats.pearsonr(b.soc,b[v])[1],
          rho98=stats.spearmanr(a.soc,a[v])[0],rho17=stats.spearmanr(b.soc,b[v])[0],rho17p=stats.spearmanr(b.soc,b[v])[1])
    R['texture']=pd.DataFrame(tex).T
    rows=[]
    for f in [1.0,1.1,1.2,1.3,1.32]:
        xf=x*f; rows.append(dict(f=f,diff=y.mean()-xf.mean(),welch_p=stats.ttest_ind(y,xf,equal_var=False).pvalue,ks_D=stats.ks_2samp(xf,y).statistic,ks_p=stats.ks_2samp(xf,y).pvalue,mw_p=stats.mannwhitneyu(y,xf,method='asymptotic').pvalue))
    R['S1']=pd.DataFrame(rows)
    rng=np.random.default_rng(1); rows=[]      # sample-specific, bidirectional method differences
    for sd in [0.1,0.2,0.3]:
        cv,rs=[],[]
        for _ in range(2000):
            xr=x*np.exp(rng.normal(0,sd,len(x))); cv.append(xr.std(ddof=1)/xr.mean()); rs.append(np.corrcoef(xr,a.silt)[0,1])
        rows.append(dict(log_sd=sd,cv98=np.mean(cv),r_silt=np.mean(rs),r_lo=np.percentile(rs,2.5),r_hi=np.percentile(rs,97.5)))
    R['S1_random']=pd.DataFrame(rows)
    return R
if __name__=='__main__':
    pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
    scope=sys.argv[1] if len(sys.argv)>1 else 'area'
    R=run(scope=='area')
    R['tests']={k:([float(u) for u in v] if isinstance(v,tuple) else float(v)) for k,v in R['tests'].items()}
    R['tests']=pd.Series(R['tests'],name='value').to_frame()
    for k,v in R.items(): v.to_csv(cfg.out(f'eda_{scope}_{k}.csv')); print(f'\n{k}\n',v.to_string(float_format=lambda u:f'{u:.3f}'))
