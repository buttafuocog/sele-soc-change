"""SOC change by soil group, with intervals computed on the difference itself."""
import numpy as np, shapely, pandas as pd, geopandas as gpd, matplotlib as mpl, matplotlib.pyplot as plt
import config as cfg
mpl.rcParams.update({'svg.fonttype':'none','font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
w=gpd.read_file(cfg.data('soil_groups.gpkg')); w['WRB']=w.WRB.str.strip()
# Repair self-intersections with method='structure', which keeps the full extent of overlapping parts. The default
# method ('linework') turns overlapping parts into holes and loses area.
w['geometry']=shapely.make_valid(w.geometry.values,method='structure',keep_collapsed=False)
w=w[w.WRB.notna()&(w.WRB!='Rock Outcrop')&(w.WRB!='Unclassified')].dissolve('WRB').reset_index()
from summarize import all_scen
JS=all_scen('joint'); IS=all_scen('indep'); G=np.load(cfg.out('sim_joint_f100.npz'))['G']
pts=gpd.GeoDataFrame(geometry=gpd.points_from_xy(G[:,0],G[:,1]),crs=w.crs)
j=gpd.sjoin(pts,w[['WRB','geometry']],predicate='within',how='left'); j=j[~j.index.duplicated()]
lab=j.WRB.values
w['km2']=w.area/1e6; tot=w.km2.sum(); share=dict(zip(w.WRB,100*w.km2/tot))
order=w.sort_values('km2',ascending=False).WRB.tolist()
names={'f100':'1.00','f110':'1.10','f120':'1.20','f132':'1.32','prior':'prior'}
rows=[]
for mname,SS in [('joint',JS),('indep',IS)]:
    for tag,(a,b) in SS.items():
      sn=names[tag]
      for g in order+['All groups']:
            m=(lab==g) if g!='All groups' else pd.notna(lab)
            Af=a[:,m].mean(1); B=b[:,m].mean(1); D=B-Af
            rows.append(dict(model=mname,group=g,share=share.get(g,100.0),nodes=int(m.sum()),f=sn,soc98=Af.mean(),soc98_lo=np.percentile(Af,2.5),soc98_hi=np.percentile(Af,97.5),
                soc17=B.mean(),soc17_lo=np.percentile(B,2.5),soc17_hi=np.percentile(B,97.5),d=D.mean(),d_lo=np.percentile(D,2.5),d_hi=np.percentile(D,97.5),P_inc=(D>0).mean(),
                ratio=np.median(B/Af),ratio_lo=np.percentile(B/Af,2.5),ratio_hi=np.percentile(B/Af,97.5)))
df=pd.DataFrame(rows); df.to_csv(cfg.out('soil_group_change.csv'),index=False)
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
print(df[(df.f.isin(['1.00','1.20']))].round(2).to_string())
# figure
fig,ax=plt.subplots(figsize=(6.5,4.6))
grp=order+['All groups']; y=np.arange(len(grp))[::-1]
spec=[('indep','1.00','#9e9e9e','o','Independent, f = 1.00',-0.25),('joint','1.00','#2c6e8f','s','Joint, f = 1.00',0.0),('joint','1.20','#c07a3e','D','Joint, f = 1.20',0.25)]
for mn,f,c,mk,lb,off in spec:
    s=df[(df.model==mn)&(df.f==f)].set_index('group').loc[grp]
    ax.errorbar(s.d,y-off,xerr=[s.d-s.d_lo,s.d_hi-s.d],fmt=mk,color=c,ms=5,lw=1.2,capsize=0,label=lb)
ax.axvline(0,color='#444',lw=0.8)
ax.set_yticks(y); ax.set_yticklabels([f'{g} ({share[g]:.1f}%)' if g in share else g for g in grp])
ax.set_xlabel('SOC change 2017 − f·1998 (g kg⁻¹), mean and 95% interval'); ax.legend(frameon=False,fontsize=8,loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=3)
fig.tight_layout()
for e in ['png','svg','pdf']: fig.savefig(cfg.out(f'soil_group_change.{e}'),dpi=300,bbox_inches='tight')
print({g:share.get(g) for g in order}, tot)
# relative change: group minus all-groups, per realisation
for mname,SS in [('joint',JS),('indep',IS)]:
    a,b=SS['f100']; allm=pd.notna(lab)
    Dall=b[:,allm].mean(1)-a[:,allm].mean(1)
    for g in order:
        m=lab==g; Dg=b[:,m].mean(1)-a[:,m].mean(1); R=Dg-Dall
        print(mname,g,'rel', round(R.mean(),2), np.percentile(R,[2.5,97.5]).round(2))
