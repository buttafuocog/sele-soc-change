"""Create the synthetic example in data/synthetic.

Nothing here is derived from the surveys analysed in the paper: the area is a made-up outline placed at sea
in the Gulf of Guinea (so it cannot be mistaken for a real site), locations are uniform random, the soil map is a random
tessellation, and SOC and texture come from a model with round, arbitrary parameters. Results obtained with these
data have no soil-science meaning.
"""
import numpy as np, pandas as pd, geopandas as gpd, os, shapely
from shapely.geometry import Polygon, Point, MultiPoint
from scipy.spatial.distance import cdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, 'data', 'synthetic'); os.makedirs(DIR, exist_ok=True)
CRS = 'EPSG:32631'; X0, Y0 = 300000., 100000.        # Gulf of Guinea
rng = np.random.default_rng(12345)

# study area: a wavy ellipse of about 8 x 6 km semi-axes
a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
r = 1 + 0.12 * np.sin(3 * a + 1) + 0.06 * np.cos(5 * a)
area = Polygon(np.c_[X0 + 8000 * r * np.cos(a), Y0 + 6000 * r * np.sin(a)])
gpd.GeoDataFrame(dict(name=['synthetic area']), geometry=[area], crs=CRS).to_file(os.path.join(DIR, 'area.gpkg'), driver='GPKG')

# soil map: 40 Voronoi cells assigned at random to eight groups plus rock outcrop
def uniform_in(poly, n):
    x0, y0, x1, y1 = poly.bounds; P = []
    while len(P) < n:
        q = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
        if poly.contains(q): P.append((q.x, q.y))
    return np.array(P)

names = ['Phaeozems', 'Cambisols', 'Luvisols', 'Regosols', 'Fluvisols', 'Leptosols', 'Calcisols', 'Arenosols', 'Rock Outcrop']
cells = [c.intersection(area) for c in shapely.voronoi_polygons(MultiPoint(uniform_in(area, 40)), extend_to=area.buffer(5000)).geoms]
lab = np.r_[names, rng.choice(names[:4], len(cells) - len(names))]
gpd.GeoDataFrame(dict(WRB=lab), geometry=cells, crs=CRS).dissolve('WRB').reset_index().to_file(os.path.join(DIR, 'soil_groups.gpkg'), driver='GPKG')

# sampling sites: 1998 inside the area; 2017 partly outside it, as when the two surveys have different extents
P98 = uniform_in(area, 80); P17 = uniform_in(area.buffer(1500), 90)
XY = np.r_[P98, P17]; t = np.r_[np.zeros(80, int), np.ones(90, int)]
D = cdist(XY, XY)
C = 0.5 * np.exp(-D / 2000) + 0.2 * np.exp(-D / 1000) * (t[:, None] == t[None, :]) + 0.3 * np.eye(len(t))
y = np.linalg.cholesky(C) @ rng.standard_normal(len(t)) + 0.2 * t
soc = np.round(18 * np.exp(0.6 * y), 1)
tex = np.round(100 * rng.dirichlet([6, 6, 5], len(t)), 1); tex[:, 2] = np.round(100 - tex[:, 0] - tex[:, 1], 1)
ID = [f'SYN98-{i+1:03d}' for i in range(80)] + [f'SYN17-{i+1:03d}' for i in range(90)]
XY = np.round(XY, 1)
pd.DataFrame(dict(ID=ID, X=XY[:, 0], Y=XY[:, 1], SOC_1999=np.where(t == 0, soc, np.nan), SOC_2017=np.where(t == 1, soc, np.nan),
                  subset=0)).to_csv(os.path.join(DIR, 'soil_data.csv'), index=False)
pd.DataFrame(dict(ID=ID, survey=np.where(t == 0, 1998, 2017), X=XY[:, 0], Y=XY[:, 1], sand=tex[:, 0], silt=tex[:, 1], clay=tex[:, 2],
                  soc=soc, subset=0)).to_csv(os.path.join(DIR, 'texture.csv'), index=False)
