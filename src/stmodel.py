"""Joint space-time model for two non-collocated SOC surveys.

Y(x,t) = mu_t + b_out*out17 [+ b_sub*subset] + S(x) + U_t(x) + e_t(x)
  Y   : Gaussian score of SOC from one anamorphosis common to both surveys
  S   : persistent spatial field, exponential cov (sS2, phiS)
  U_t : year-specific fields, independent between years, exp cov (sU2_t, phiU)
  e_t : nugget (measurement error + micro-scale), variance tau2_t
Cross-time covariance: C_{98,17}(h) = sS2 * exp(-h/phiS)
Parameterisation used for profiling: v_t = sS2 + sU2_t (structured variance per year),
r = sS2 / sqrt(v98 v17)  (cross-time correlation of the structured signal at h=0,
when phiS = phiU it is the correlation at every lag).
"""
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
import config as cfg
from anam import Anamorphosis

ANAM = None      # set by load()

def load(path=None):
    """Read soil_data.csv (ID, X, Y, SOC_1999, SOC_2017, subset; one SOC column filled per row) and add
    t (0 = 1998, 1 = 2017), the Gaussian score y of the pooled anamorphosis, and out17, which flags 2017
    samples outside the study area so that the 2017 mean is estimated inside it only."""
    global ANAM
    d = pd.read_csv(path or cfg.data('soil_data.csv'), dtype={'ID': str})
    d['t'] = np.where(d.SOC_1999.notna(), 0, 1)
    d['soc'] = d.SOC_2017.fillna(d.SOC_1999)
    d['fe'] = d.subset.fillna(0).astype(int) if 'subset' in d else 0
    if not cfg.INCLUDE_SUBSET:
        d = d[d.fe == 0]
    if cfg.DROP_LOW:
        d = d[d.soc > 1.0]
    d = d.reset_index(drop=True)
    area = gpd.read_file(cfg.data('area.gpkg')).union_all()
    inside = gpd.GeoSeries(gpd.points_from_xy(d.X, d.Y)).within(area).values
    d['out17'] = ((d.t == 1) & ~inside).astype(int)
    d['zf'] = np.where(d.t == 0, d.soc * cfg.F, d.soc)
    ANAM = Anamorphosis(d.zf.values, K=30)
    d['y'] = ANAM.y_data
    return d


def cov_blocks(p, X1, t1, X2, t2, nug=True):
    """p: dict with sS2, phiS, sU2 (len2), phiU (len2), tau2 (len2)."""
    D = cdist(X1, X2)
    C = p['sS2'] * np.exp(-D / p['phiS'])
    same = (t1[:, None] == t2[None, :])
    for k in (0, 1):
        m = same & (t1[:, None] == k)
        C[m] += p['sU2'][k] * np.exp(-D[m] / p['phiU'][k])
        if nug:
            m0 = m & (D < 1e-6)
            C[m0] += p['tau2'][k]
    return C


def design(d, fe_effect=True):
    cols = [np.ones(len(d)), d.t.values.astype(float)]
    if fe_effect and d.fe.sum() > 0:
        cols.append(d.fe.values.astype(float))
    if 'out17' in d and d.out17.sum() > 0:
        cols.append(d.out17.values.astype(float))
    return np.column_stack(cols)


def unpack(theta, fixed):
    """theta in log/logit space. fixed may contain 'r' (profile) and 'shared_phiU'."""
    q = dict(fixed)
    it = iter(theta)
    v98 = np.exp(next(it)); v17 = np.exp(next(it))
    r = q['r'] if 'r' in q else 1 / (1 + np.exp(-next(it)))
    phiS = np.exp(next(it))
    if q.get('shared_phiU', True):
        a = np.exp(next(it)); phiU = (a, a)
    else:
        phiU = (np.exp(next(it)), np.exp(next(it)))
    tau2 = (np.exp(next(it)), np.exp(next(it)))
    sS2 = r * np.sqrt(v98 * v17)
    sU2 = (max(v98 - sS2, 1e-8), max(v17 - sS2, 1e-8))
    # enforce sS2 <= min(v): otherwise penalise
    pen = 0.0
    if sS2 > min(v98, v17):
        pen = 1e3 * (sS2 - min(v98, v17)) ** 2 + 1e2
    return dict(sS2=sS2, phiS=phiS, sU2=sU2, phiU=phiU, tau2=tau2, r=r, v=(v98, v17)), pen


def negloglik(theta, d, fixed, Xd, reml=True):
    p, pen = unpack(theta, fixed)
    X = d[['X', 'Y']].values / 1.0
    t = d.t.values
    C = cov_blocks(p, X, t, X, t)
    try:
        cf = cho_factor(C, lower=True)
    except np.linalg.LinAlgError:
        return 1e10
    y = d.y.values
    Ci_X = cho_solve(cf, Xd)
    XtCiX = Xd.T @ Ci_X
    beta = np.linalg.solve(XtCiX, Ci_X.T @ y)
    res = y - Xd @ beta
    ll = -0.5 * (2 * np.sum(np.log(np.diag(cf[0]))) + res @ cho_solve(cf, res))
    if reml:
        ll += -0.5 * np.linalg.slogdet(XtCiX)[1]
    return -ll + pen


def fit(d, fixed=None, fe_effect=True, starts=None, reml=True):
    fixed = fixed or {}
    Xd = design(d, fe_effect)
    if starts is None:
        starts = []
        for r0 in ([0.0] if 'r' in fixed else [-1.0, 0.5, 2.0]):
            for phS in (3000., 8000.):
                for phU in (800., 2500.):
                    s = [np.log(0.15), np.log(0.25)]
                    if 'r' not in fixed:
                        s.append(r0)
                    s.append(np.log(phS))
                    s += [np.log(phU)] if fixed.get('shared_phiU', True) else [np.log(phU), np.log(phU)]
                    s += [np.log(0.08), np.log(0.12)]
                    starts.append(np.array(s))
    best = None
    for s in starts:
        try:
            o = minimize(negloglik, s, args=(d, fixed, Xd, reml), method='Nelder-Mead',
                         options=dict(maxiter=6000, maxfev=6000, xatol=1e-4, fatol=1e-6))
            o = minimize(negloglik, o.x, args=(d, fixed, Xd, reml), method='L-BFGS-B')
        except Exception:
            continue
        if best is None or o.fun < best.fun:
            best = o
    p, _ = unpack(best.x, fixed)
    # GLS beta and its covariance
    X = d[['X', 'Y']].values; t = d.t.values
    C = cov_blocks(p, X, t, X, t)
    cf = cho_factor(C, lower=True)
    Ci_X = cho_solve(cf, Xd)
    XtCiX = Xd.T @ Ci_X
    beta = np.linalg.solve(XtCiX, Ci_X.T @ d.y.values)
    p['beta'] = beta
    p['beta_cov'] = np.linalg.inv(XtCiX)
    p['nll'] = best.fun
    p['theta'] = best.x
    p['fixed'] = fixed
    p['fe_effect'] = fe_effect
    return p


def describe(p):
    out = {k: p[k] for k in ('sS2', 'phiS', 'r', 'nll')}
    out.update(sU2_98=p['sU2'][0], sU2_17=p['sU2'][1], phiU_98=p['phiU'][0], phiU_17=p['phiU'][1],
               tau2_98=p['tau2'][0], tau2_17=p['tau2'][1])
    for i, b in enumerate(p['beta']):
        out[f'beta{i}'] = b
        out[f'se_beta{i}'] = np.sqrt(p['beta_cov'][i, i])
    return out
