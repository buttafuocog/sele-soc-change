"""Write the simulated maps as GeoTIFF (200 m cells, CRS of area.gpkg)."""
import numpy as np, geopandas as gpd, rasterio, os
import config as cfg
from rasterio.transform import from_origin
from summarize import all_scen
G=np.load(cfg.out('sim_joint_f100.npz'))['G']; step=200.
xs=np.unique(G[:,0]); ys=np.unique(G[:,1])
x0=xs.min()-step/2; y1=ys.max()+step/2
nx=int(round((xs.max()-xs.min())/step))+1; ny=int(round((ys.max()-ys.min())/step))+1
col=np.round((G[:,0]-xs.min())/step).astype(int); row=np.round((ys.max()-G[:,1])/step).astype(int)
tr=from_origin(x0,y1,step,step); ND=-9999.
out=cfg.out('rasters'); os.makedirs(out,exist_ok=True)
CRS=gpd.read_file(cfg.data('area.gpkg')).crs
def write(name,z,desc):
    a=np.full((ny,nx),ND,np.float32); a[row,col]=z
    with rasterio.open(f'{out}/{name}.tif','w',driver='GTiff',height=ny,width=nx,count=1,dtype='float32',crs=CRS,transform=tr,nodata=ND,compress='lzw') as dst:
        dst.write(a,1); dst.set_band_description(1,desc); dst.update_tags(description=desc)
# Table 1 classes: <0.1, 0.1-0.4, 0.4-0.6, 0.6-0.9, >0.9 (0.9 itself belongs to class 4)
cls=lambda P: 1+(P>=0.1)+(P>=0.4)+(P>0.6)+(P>0.9)
lab={'f100':'f=1.00','f110':'f=1.10','f120':'f=1.20','f132':'f=1.32','prior':'f mixture (prior ln f ~ N(ln 1.25, 0.10^2))'}
for kind in ['joint','indep']:
    for tag,(a,b) in all_scen(kind).items():
        if kind=='joint' and tag=='f100':
            write('joint_SOC1998_Etype',a.mean(0),'SOC 1998 E-type (g/kg), Walkley-Black units (f=1)'); write('joint_SOC1998_SD',a.std(0),'SOC 1998 SD (g/kg), f=1')
            write('joint_SOC2017_Etype',b.mean(0),'SOC 2017 E-type (g/kg)'); write('joint_SOC2017_SD',b.std(0),'SOC 2017 SD (g/kg)')
        D=b-a; Dc=D-D.mean(1,keepdims=True); P=(D>0).mean(0); Pc=(Dc>0).mean(0); L=lab[tag]
        write(f'{kind}_{tag}_dSOC_Etype',D.mean(0),f'{kind}, {L}: E-type SOC change 2017-1998 (g/kg)')
        write(f'{kind}_{tag}_dSOC_SD',D.std(0),f'{kind}, {L}: SD of SOC change (g/kg)')
        write(f'{kind}_{tag}_P_increase',P,f'{kind}, {L}: P(dSOC>0)')
        write(f'{kind}_{tag}_P_increase_class',cls(P).astype(float),f'{kind}, {L}: Table 1 class 1=<0.1 2=0.1-0.4 3=0.4-0.6 4=0.6-0.9 5=>0.9')
        write(f'{kind}_{tag}_Pc_relative_increase',Pc,f'{kind}, {L}: P(centred dSOC>0)')
print(len(os.listdir(out)))
