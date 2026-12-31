import numpy as np
import rgsafemath as sm
from scipy.linalg import solve_triangular

from probsamplers import _aux


class MultivariateNormal:
    # Static member
    rng = np.random.default_rng()

    def __init__(self, mu, covMat):
        self.mean = np.asarray(mu, dtype=np.float64)
        self.dim = self.mean.shape[0]
        self.constant = -0.5 * sm.ln_certified(2.0 * np.pi) * self.dim
        self.covMat = np.asarray(covMat, dtype=np.float64)
        assert self.covMat.shape == (self.dim, self.dim)
        if hasattr(sm, "spd_factor_ozaki_adaptive"):
            self.covL, full_log_det, _ = sm.spd_factor_ozaki_adaptive(self.covMat)
            self.logDet = 0.5 * full_log_det
        else:
            self.covL = np.linalg.cholesky(self.covMat)
            diag = np.ascontiguousarray(self.covL.diagonal(), dtype=np.float64)
            self.logDet = sm.repro_sum(sm.ln_certified_slice(diag))

    @staticmethod
    def getNormal():
        def draw():
            pv = lambda: MultivariateNormal.rng.standard_normal() * 2 - 1
            x = pv()
            y = pv()
            return _aux.structs.drawvals(res=(x**2 + y**2), x=x, y=y)

        w = draw()
        while w.res >= 1.0:
            w = draw()
        return w.x * np.sqrt((-2.0 * sm.ln_certified(float(w.res))) / w.res)

    @staticmethod
    def getMVNSample(dim):
        dist = MultivariateNormal(np.zeros(dim), np.eye(dim))
        return dist.getSample()

    def getSample(self):
        return MultivariateNormal.rng.multivariate_normal(
            self.mean, self.covMat
        )

    def _whiten(self, x):
        diff = np.ascontiguousarray(self.mean - x, dtype=np.float64)
        return solve_triangular(self.covL, diff, lower=True)

    def logDensity(self, x):
        """Return the normal log density at x."""
        diff = np.ascontiguousarray(self.mean - x, dtype=np.float64)
        try:
            grad, _, _ = sm.spd_solve_refine(
                self.covMat, diff, max_iters=4, tol=0.0
            )
            sq = sm.repro_dot(diff, grad)
        except ValueError:
            z = np.ascontiguousarray(self._whiten(x), dtype=np.float64)
            sq = sm.repro_dot(z, z)
        # logDet is the log determinant of L, where covariance = L L.T.
        return sm.repro_sum(
            np.array([self.constant, -self.logDet, -0.5 * sq], dtype=np.float64)
        )

    def gradLogDensity(self, x):
        """Return the gradient of the log density with respect to x."""
        diff = np.ascontiguousarray(self.mean - x, dtype=np.float64)
        try:
            grad, _, _ = sm.spd_solve_refine(
                self.covMat, diff, max_iters=4, tol=0.0
            )
            return grad
        except ValueError:
            return solve_triangular(
                self.covL, self._whiten(x), lower=True, trans="T"
            )

    def __repr__(self):
        return f"mu: {self.mean} \t logDet: {self.logDet} \n cov: {self.covMat}\n covL: {self.covL}\n"
