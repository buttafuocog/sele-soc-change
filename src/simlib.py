import scipy.fft as sfft
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
import geopandas as gpd


def make_grid(domain, step=200.):
    minx, miny, maxx, maxy = domain.bounds
    xs = np.arange(np.floor(minx / step) * step + step / 2, maxx, step)
    ys = np.arange(np.floor(miny / step) * step + step / 2, maxy, step)
    XX, YY = np.meshgrid(xs, ys)
    pts = gpd.GeoSeries(gpd.points_from_xy(XX.ravel(), YY.ravel()))
    inside = pts.within(domain).values
    return np.column_stack([XX.ravel()[inside], YY.ravel()[inside]])


class CE:
    """Circulant-embedding simulator of a stationary exponential field on a regular grid."""
    def __init__(self, x0, y0, nx, ny, dx, pad=2.5):
        from scipy.fft import next_fast_len
        self.x0, self.y0, self.nx, self.ny, self.dx = x0, y0, nx, ny, dx
        self.Mx = next_fast_len(int(nx * pad))
        self.My = next_fast_len(int(ny * pad))
        ix = np.minimum(np.arange(self.Mx), self.Mx - np.arange(self.Mx))
        iy = np.minimum(np.arange(self.My), self.My - np.arange(self.My))
        self.H = np.sqrt((iy[:, None] * dx) ** 2 + (ix[None, :] * dx) ** 2)
        self.cache = {}

    def sqrt_eig(self, phi):
        key = round(phi, 3)
        if key not in self.cache:
            lam = sfft.fft2(np.exp(-self.H / phi)).real
            lam[lam < 0] = 0
            self.cache = {key: np.sqrt(lam / lam.size)} if len(self.cache) > 50 else {**self.cache, key: np.sqrt(lam / lam.size)}
        return self.cache[key]

    def sim(self, phi, var, rng):
        s = self.sqrt_eig(phi)
        z = rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape)
        f = sfft.fft2(s * z, workers=-1)
        return np.sqrt(var) * f.real[:self.ny, :self.nx]

    def at(self, field, P):
        j = np.clip(np.round((P[:, 0] - self.x0) / self.dx).astype(int), 0, self.nx - 1)
        i = np.clip(np.round((P[:, 1] - self.y0) / self.dx).astype(int), 0, self.ny - 1)
        return field[i, j]


def joint_condsim(p, beta, d, G, ce, rng, nreal=1, nugget=False):
    """Joint conditional simulation of the Gaussian SOC score in 1998 and 2017 on nodes G.
    p: cov params; beta: fixed effects in the order of stmodel.design. Returns arrays (nreal, nG) for the
    two years, with the nugget added if nugget=True."""
    X = d[['X', 'Y']].values; t = d.t.values
    from stmodel import design
    Xd = design(d, True)
    beta = np.r_[beta, np.zeros(Xd.shape[1] - len(beta))] if len(beta) < Xd.shape[1] else np.asarray(beta)[:Xd.shape[1]]
    Ddd = cdist(X, X); Dgd = cdist(G, X)
    same = t[:, None] == t[None, :]
    C = p['sS2'] * np.exp(-Ddd / p['phiS'])
    for k in (0, 1):
        m = same & (t[:, None] == k)
        C[m] += p['sU2'][k] * np.exp(-Ddd[m] / p['phiU'][k])
    C[np.diag_indices_from(C)] += np.where(t == 0, p['tau2'][0], p['tau2'][1])
    cf = cho_factor(C, lower=True)
    ES = p['sS2'] * np.exp(-Dgd / p['phiS'])
    W = []
    for k in (0, 1):
        Cg = ES + (t[None, :] == k) * p['sU2'][k] * np.exp(-Dgd / p['phiU'][k])
        W.append(cho_solve(cf, Cg.T).T)  # nG x n
    r = d.y.values - Xd @ beta
    out98, out17 = [], []
    for _ in range(nreal):
        S = ce.sim(p['phiS'], p['sS2'], rng)
        U = [ce.sim(p['phiU'][k], max(p['sU2'][k], 0), rng) for k in (0, 1)]
        zu = ce.at(S, X) + np.where(t == 0, ce.at(U[0], X), ce.at(U[1], X)) \
            + rng.standard_normal(len(d)) * np.sqrt(np.where(t == 0, p['tau2'][0], p['tau2'][1]))
        Sg = ce.at(S, G)
        res = []
        for k in (0, 1):
            sig_u = Sg + ce.at(U[k], G)
            res.append(W[k] @ r + sig_u - W[k] @ zu)
        e98 = rng.standard_normal(len(G)) * np.sqrt(p['tau2'][0]) if nugget else 0.0
        e17 = rng.standard_normal(len(G)) * np.sqrt(p['tau2'][1]) if nugget else 0.0
        out98.append(beta[0] + res[0] + e98)
        out17.append(beta[0] + beta[1] + res[1] + e17)
    return np.array(out98), np.array(out17)


def ce_for(G, d, dx=100.):
    allp = np.vstack([G, d[['X', 'Y']].values])
    x0 = np.floor(allp[:, 0].min() / dx) * dx - dx
    y0 = np.floor(allp[:, 1].min() / dx) * dx - dx
    nx = int(np.ceil((allp[:, 0].max() - x0) / dx)) + 2
    ny = int(np.ceil((allp[:, 1].max() - y0) / dx)) + 2
    return CE(x0, y0, nx, ny, dx)


def corr_length(G, z, lags=np.arange(250, 8001, 250)):
    """distance at which the empirical correlation of the E-type change map drops below 1/e"""
    rng = np.random.default_rng(0)
    i = rng.choice(len(G), min(len(G), 2500), replace=False)
    Dm = cdist(G[i], G[i]); zz = (z[i] - z[i].mean()) / z[i].std()
    prod = zz[:, None] * zz[None, :]
    for h in lags:
        m = (Dm > h - 125) & (Dm <= h + 125)
        if m.any() and prod[m].mean() < np.exp(-1):
            return h
    return lags[-1]
