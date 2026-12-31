# Common
import abc
import numpy as np
import rgsafemath as sm

# Internal libraries
import probsamplers.distributions as pbsd
from probsamplers import _aux


class baseTargetDistrib(metaclass=abc.ABCMeta):
    def __init__(self, xmin, xmax):
        self.xmin = xmin
        self.xmax = xmax

    @classmethod
    def __subclasshook__(cls, subclass):
        return (
            hasattr(subclass, "logDensity")
            and callable(subclass.logDensity)
            and hasattr(subclass, "gradLogDensity")
            and callable(subclass.gradLogDensity)
            or NotImplemented
        )

    @abc.abstractmethod
    def logDensity(self, x):
        """Return the log of the probability density"""
        raise NotImplementedError

    @abc.abstractmethod
    def gradLogDensity(self, x):
        """Returns the gradient of the probability density"""
        raise NotImplementedError

    def plotDensity(
        self,
        xlim={"low": -1.5, "high": 1.5},
        ylim={"low": -1.5, "high": 1.5},
        nstep=200,
    ):
        x = np.linspace(xlim["low"], xlim["high"], nstep)
        y = np.linspace(ylim["low"], ylim["high"], nstep)
        xx, yy = np.meshgrid(x, y)
        zz = np.zeros((nstep, nstep))
        for i in np.arange(0, nstep):
            for j in np.arange(0, nstep):
                zz[i, j] = sm.exp_certified(
                    float(self.logDensity([xx[i, j], yy[i, j]]))
                )
        return _aux.structs.plotvals(xx=xx, yy=yy, zz=zz)


class rosenbrockBanana(baseTargetDistrib):
    def __init__(
        self,
        xmin=-6,
        xmax=6,
        alpha=2,
        beta=0.2,
        mu=np.array([0, 4]),
        cov=np.array([1, 0.5, 0.5, 1]).reshape(2, 2),
    ):
        super().__init__(xmin, xmax)
        self.alpha = alpha
        self.beta = beta
        self.pdistrib = pbsd.mvn.MultivariateNormal(mu, cov)

    def getYvec(self, x):
        assert len(x) == 2
        yvec = np.zeros(2)
        yvec[0] = x[0] / self.alpha
        yvec[1] = x[1] * self.alpha + self.alpha * self.beta * (
            x[0] ** 2 + self.alpha**2
        )
        return yvec

    def logDensity(self, x):
        """Return the log probability of the Banana function"""
        return self.pdistrib.logDensity(self.getYvec(x))

    def gradLogDensity(self, x):
        y = self.getYvec(x)  # Uses x[1]
        grad = self.pdistrib.gradLogDensity(y)
        gradx0 = (
            grad[0] / self.alpha + grad[1] * self.alpha * self.beta * 2 * x[0]
        )
        gradx1 = grad[1] * self.alpha
        return np.array([gradx0, gradx1])


class donutDistrib(baseTargetDistrib):
    def __init__(self, xmin=-6, xmax=6, radius=2.6, sigma2=0.033):
        super().__init__(xmin, xmax)
        self.radius = radius
        self.sigma2 = sigma2

    def logDensity(self, x):
        arr = np.ascontiguousarray(x, dtype=np.float64)
        rval = sm.blue_norm2(arr)
        diff = rval - self.radius
        return -(diff * diff) / self.sigma2

    def gradLogDensity(self, x):
        arr = np.ascontiguousarray(x, dtype=np.float64)
        rval = sm.blue_norm2(arr)
        if rval == 0.0:
            return np.zeros_like(arr)
        scale = -2.0 * (rval - self.radius) / (rval * self.sigma2)
        return scale * arr


class funnelDistrib(baseTargetDistrib):
    def __init__(self, xmin=-6, xmax=6):
        super().__init__(xmin, xmax)

    def f(self, x, m, s):
        s_val = float(s)
        c = -0.5 * sm.ln_certified(2.0 * np.pi)
        ln_s = sm.ln_certified(s_val)
        z = (float(x) - float(m)) / s_val
        return sm.repro_sum(
            np.array([c, -ln_s, -0.5 * z * z], dtype=np.float64)
        )

    def dfdx(self, x, m, s):
        return -(x - m) / (s * s)

    def dfds(self, x, m, s):
        return ((x - m) ** 2 - s * s) / (s**3)

    def logDensity(self, x_):
        x = np.array([float(x_[1]) - 2.0, float(x_[0])], dtype=np.float64)
        m0 = m1 = 0.0
        s0 = 3.0
        s1 = sm.exp_certified(float(x[0]) / 2.0)
        return sm.repro_sum(
            np.array(
                [self.f(x[0], m0, s0), self.f(x[1], m1, s1)], dtype=np.float64
            )
        )

    def gradLogDensity(self, x_):
        x = np.array([float(x_[1]) - 2.0, float(x_[0])], dtype=np.float64)
        m0 = m1 = 0.0
        s0 = 3.0
        s1 = sm.exp_certified(float(x[0]) / 2.0)
        df_dx0 = self.dfdx(x[0], m0, s0) + 0.5 * s1 * self.dfds(x[1], m1, s1)
        df_dx1 = self.dfdx(x[1], m1, s1)
        return np.array([df_dx1, df_dx0], dtype=np.float64)
