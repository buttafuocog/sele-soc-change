"""Bayesian fit (adaptive Metropolis) of the joint space-time model, REML-integrated likelihood
(flat prior on fixed effects, which are drawn afterwards from their conditional Gaussian)."""
import numpy as np, pandas as pd, pickle, time
import config as cfg
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from stmodel import load, design

d = load()
X = d[['X', 'Y']].values
t = d.t.values
y = d.y.values
Xd = design(d, True)
D = cdist(X, X)
same = t[:, None] == t[None, :]
m98 = same & (t[:, None] == 0)
m17 = same & (t[:, None] == 1)
I98 = np.diag(t == 0).astype(float)
I17 = np.diag(t == 1).astype(float)

# Prior bounds. phi >= 200 m: the data cannot resolve shorter ranges, which act as nugget.
# (The REML estimate of phi_U can fall below this bound; the chain then starts at 400 m.)
LO = dict(v=np.log(0.005), phi=np.log(200.), tau=np.log(1e-4))
HI = dict(v=np.log(2.0), phi=np.log(30000.), tau=np.log(1.0))


def params(th):
    v98, v17 = np.exp(th[0]), np.exp(th[1])
    r = 1 / (1 + np.exp(-th[2]))
    phiS, phiU = np.exp(th[3]), np.exp(th[4])
    t98, t17 = np.exp(th[5]), np.exp(th[6])
    sS2 = r * np.sqrt(v98 * v17)
    return dict(sS2=sS2, phiS=phiS, sU2=(v98 - sS2, v17 - sS2), phiU=(phiU, phiU), tau2=(t98, t17), r=r, v=(v98, v17))


def logpost(th):
    # bounds (uniform priors on log scale); r ~ U(0,1) -> Jacobian r(1-r)
    if not (LO['v'] < th[0] < HI['v'] and LO['v'] < th[1] < HI['v']):
        return -np.inf
    if not (LO['phi'] < th[3] < HI['phi'] and LO['phi'] < th[4] < HI['phi']):
        return -np.inf
    if not (LO['tau'] < th[5] < HI['tau'] and LO['tau'] < th[6] < HI['tau']):
        return -np.inf
    p = params(th)
    if p['sU2'][0] < 0 or p['sU2'][1] < 0:
        return -np.inf
    r = p['r']
    C = p['sS2'] * np.exp(-D / p['phiS'])
    EU = np.exp(-D / p['phiU'][0])
    C = C + p['sU2'][0] * EU * m98 + p['sU2'][1] * EU * m17 + p['tau2'][0] * I98 + p['tau2'][1] * I17
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        return -np.inf
    cf = (L, True)
    CiX = cho_solve(cf, Xd)
    XtCiX = Xd.T @ CiX
    beta = np.linalg.solve(XtCiX, CiX.T @ y)
    res = y - Xd @ beta
    ll = -np.sum(np.log(np.diag(L))) - 0.5 * res @ cho_solve(cf, res) - 0.5 * np.linalg.slogdet(XtCiX)[1]
    return ll + np.log(r * (1 - r))


def beta_draw(th, rng):
    p = params(th)
    C = p['sS2'] * np.exp(-D / p['phiS'])
    EU = np.exp(-D / p['phiU'][0])
    C = C + p['sU2'][0] * EU * m98 + p['sU2'][1] * EU * m17 + p['tau2'][0] * I98 + p['tau2'][1] * I17
    cf = cho_factor(C, lower=True)
    CiX = cho_solve(cf, Xd)
    V = np.linalg.inv(Xd.T @ CiX)
    b = V @ (CiX.T @ y)
    return rng.multivariate_normal(b, V)


def ess(x):
    """effective sample size (initial positive sequence of autocorrelations)"""
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n); a = np.fft.irfft(f * np.conj(f))[:n]; a = a / a[0]
    s = 1.0
    for k in range(1, n - 1, 2):
        g = a[k] + a[k + 1]
        if g < 0: break
        s += 2 * g
    return n / s


if __name__ == '__main__':
    rng = np.random.default_rng(20261123)
    fits = pickle.load(open(cfg.out(f'fits_{cfg.TAG}.pkl'), 'rb'))
    p0 = fits['joint']
    # start: ML values, moved inside prior support
    th = np.array([np.log(p0['v'][0]), np.log(p0['v'][1]), 1.5, np.log(p0['phiS']), np.log(800.),
                   np.log(0.03), np.log(p0['tau2'][1])])
    rmax = np.sqrt(min(p0['v']) / max(p0['v'])); r0 = 0.8 * rmax
    th[2] = np.log(r0 / (1 - r0)); th[4] = np.log(max(p0['phiU'][0], 400.)); th[5] = np.log(max(p0['tau2'][0], 0.01)); th[6] = np.log(max(p0['tau2'][1], 0.01))
    lp = logpost(th)
    assert np.isfinite(lp), 'invalid start'
    print('start', th, lp, flush=True)
    n_iter, burn = cfg.NITER, cfg.BURN
    chain = np.empty((n_iter, 7)); lps = np.empty(n_iter)
    S = np.diag([0.1, 0.1, 0.5, 0.15, 0.3, 0.5, 0.1]) ** 2
    acc = 0; t0 = time.time()
    for i in range(n_iter):
        if i > 2000 and i % 1000 == 0:
            S = np.cov(chain[max(0, i - 20000):i].T) * 2.38 ** 2 / 7 + 1e-8 * np.eye(7)
        prop = rng.multivariate_normal(th, S)
        lq = logpost(prop)
        if np.log(rng.uniform()) < lq - lp:
            th, lp = prop, lq; acc += 1
        chain[i] = th; lps[i] = lp
        if i % 10000 == 0:
            print(i, acc / (i + 1), lp, time.time() - t0, flush=True)
    post = chain[burn:]
    pickle.dump(dict(chain=chain, lps=lps, burn=burn, acc=acc / n_iter), open(cfg.out(f'mcmc_{cfg.TAG}.pkl'), 'wb'))
    df = pd.DataFrame([dict(r=q['r'], sS2=q['sS2'], phiS=q['phiS'], sU2_98=q['sU2'][0], sU2_17=q['sU2'][1],
                            phiU=q['phiU'][0], tau98=q['tau2'][0], tau17=q['tau2'][1]) for q in map(params, post[::50])])
    tab = df.describe(percentiles=[.025, .5, .975]).T
    tab['ess'] = [ess(np.log(df[c].values)) for c in df]
    tab.to_csv(cfg.out(f'posterior_{cfg.TAG}.csv'))
    print(tab.round(4).to_string())
    print('acc', acc / n_iter)
