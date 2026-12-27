"""REML fit of the joint model and of the independent model (r = 0), with the likelihood-ratio test of independence.
PROFILE=1 also writes the profile likelihood of the cross-time correlation r."""
import numpy as np, pickle, os, pandas as pd
from scipy.stats import chi2
import config as cfg
from stmodel import load, fit, describe

d = load()
res = {'joint': fit(d, {}, True), 'indep': fit(d, {'r': 0.0}, True)}
pickle.dump(res, open(cfg.out(f'fits_{cfg.TAG}.pkl'), 'wb'))
tab = pd.DataFrame({k: describe(v) for k, v in res.items()})
tab.to_csv(cfg.out(f'fits_{cfg.TAG}.csv'))
print(cfg.TAG, tab.round(4).to_string())
lr = 2 * (res['indep']['nll'] - res['joint']['nll'])
# chi-square with 1 df; r = 0 lies on the boundary of the parameter space, so this p-value is conservative
print(f'LR test of independence: {lr:.2f}, p = {chi2.sf(lr, 1):.4f}')
if os.environ.get('PROFILE') == '1':
    best = res['joint']['nll']; rows = []
    for r in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
        p = fit(d, {'r': r}, True); rows.append(dict(r=r, nll=p['nll'], dev=2 * (p['nll'] - best)))
    pd.DataFrame(rows).to_csv(cfg.out(f'profile_r_{cfg.TAG}.csv'), index=False)
