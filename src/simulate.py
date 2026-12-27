"""Conditional simulation of SOC in both years on a 200 m grid: joint model (one posterior draw per realisation)
and independent baseline (REML parameters, zero cross-time covariance)."""
import numpy as np, pickle, time
import geopandas as gpd
import config as cfg, stmodel, mcmc
from stmodel import load
from simlib import make_grid, ce_for, joint_condsim

TAG, N = cfg.TAG, cfg.NSIM
d = load(); dom = gpd.read_file(cfg.data('area.gpkg')).union_all(); G = make_grid(dom, 200.); ce = ce_for(G, d)
print('nodes', len(G), flush=True)
rng = np.random.default_rng(42)
m = pickle.load(open(cfg.out(f'mcmc_{TAG}.pkl'), 'rb')); post = m['chain'][m['burn']:]
idx = np.linspace(0, len(post) - 1, N).astype(int)
Y98 = np.empty((N, len(G)), np.float32); Y17 = np.empty_like(Y98); B = []; R = []
t0 = time.time()
for k, i in enumerate(idx):
    th = post[i]; p = mcmc.params(th); b = mcmc.beta_draw(th, rng); B.append(b); R.append(p['r'])
    a, c = joint_condsim(p, b, d, G, ce, rng, 1, nugget=True); Y98[k] = a[0]; Y17[k] = c[0]
np.savez_compressed(cfg.out(f'sim_joint_{TAG}.npz'), gy=stmodel.ANAM.gy, gz=stmodel.ANAM.gz, Y98=Y98, Y17=Y17, B=np.array(B), R=np.array(R), G=G)
p = pickle.load(open(cfg.out(f'fits_{TAG}.pkl'), 'rb'))['indep']
for k in range(N):
    bb = rng.multivariate_normal(p['beta'], p['beta_cov'])
    a, c = joint_condsim(p, bb, d, G, ce, rng, 1, nugget=True); Y98[k] = a[0]; Y17[k] = c[0]
np.savez_compressed(cfg.out(f'sim_indep_{TAG}.npz'), gy=stmodel.ANAM.gy, gz=stmodel.ANAM.gz, Y98=Y98, Y17=Y17, G=G)
print('done', time.time() - t0)
