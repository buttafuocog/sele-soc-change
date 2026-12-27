"""Gaussian anamorphosis with normalised Hermite polynomials (as in Isatis / Rivoirard 1994).
Fitted on the pooled data of both surveys. Phi(y) = sum_k psi_k H_k(y), H_k normalised (E[H_k^2] = 1)."""
import numpy as np
from scipy import stats
from math import factorial, sqrt


def hermite_norm(y, K):
    """normalised Hermite polynomials H_0..H_{K} evaluated at y (Rivoirard convention, H_1 = -y)"""
    y = np.asarray(y, float)
    H = np.zeros((K + 1,) + y.shape)
    H[0] = 1.0
    if K >= 1: H[1] = -y
    for k in range(1, K):
        H[k + 1] = -(y * H[k]) / np.sqrt(k + 1) - np.sqrt(k / (k + 1)) * H[k - 1]
    return H


class Anamorphosis:
    def __init__(self, z, K=30, zmin=None, zmax=None, ymax=4.0):
        z = np.asarray(z, float)
        self.n = len(z); self.K = K
        r = stats.rankdata(z)
        self.y_data = stats.norm.ppf((r - 0.5) / self.n)          # normal scores (ties averaged)
        zs = np.sort(z); ys = np.sort(self.y_data)
        self.zmin = zmin if zmin is not None else max(0.5 * zs[0], 0.1)
        self.zmax = zmax if zmax is not None else 1.25 * zs[-1]
        # empirical anamorphosis: piecewise linear through (normal score, z), tails to bounds at +-ymax
        self.ey = np.r_[-ymax, ys, ymax]; self.ez = np.r_[self.zmin, zs, self.zmax]
        # Hermite coefficients by Gauss-Hermite quadrature of the empirical anamorphosis
        x, wq = np.polynomial.hermite_e.hermegauss(200)
        wq = wq / np.sqrt(2 * np.pi)
        phi = np.interp(x, self.ey, self.ez)
        H = hermite_norm(x, K)
        self.psi = (H * phi * wq).sum(axis=1)
        # monotone, bounded back-transform table
        self.gy = np.linspace(-6, 6, 4801)
        g = (self.psi[:, None] * hermite_norm(self.gy, K)).sum(0)
        g = np.clip(g, self.zmin, self.zmax)
        lo = self.gy < 0
        # enforce monotonicity outward from 0
        i0 = np.searchsorted(self.gy, 0)
        g[i0:] = np.maximum.accumulate(g[i0:])
        g[:i0] = np.minimum.accumulate(g[:i0][::-1])[::-1]
        g[:i0] = np.minimum(g[:i0], g[i0])
        self.gz = g
        self.n_nonmono = int(np.sum(np.diff((self.psi[:, None] * hermite_norm(np.linspace(-3, 3, 601), K)).sum(0)) < 0))

    def back(self, y):
        return np.interp(y, self.gy, self.gz)

    def forward(self, z):
        """Gaussian value of a given z by inverting the (monotone) model"""
        return np.interp(z, self.gz, self.gy)

    def variance_check(self, z):
        return dict(var_data=np.var(z), var_model=float(np.sum(self.psi[1:] ** 2)), mean_data=np.mean(z), mean_model=self.psi[0])
