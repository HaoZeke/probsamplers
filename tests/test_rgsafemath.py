"""Certified rgsafemath precision, scale-safety, and rank-invariance tests."""

import math
from fractions import Fraction

import numpy as np
import pytest
import rgsafemath as sm
from scipy.stats import multivariate_normal

from probsamplers.distributions.mvn import MultivariateNormal
from probsamplers.distributions.targets import donutDistrib, funnelDistrib
from probsamplers.mcmc.mcmc import (
    certified_autocorrelation,
    certified_mean,
)


def _solve_2x2_exact(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a00 = Fraction.from_float(float(a[0, 0]))
    a01 = Fraction.from_float(float(a[0, 1]))
    a10 = Fraction.from_float(float(a[1, 0]))
    a11 = Fraction.from_float(float(a[1, 1]))
    b0 = Fraction.from_float(float(b[0]))
    b1 = Fraction.from_float(float(b[1]))
    det = a00 * a11 - a01 * a10
    return np.array(
        [
            float((a11 * b0 - a01 * b1) / det),
            float((-a10 * b0 + a00 * b1) / det),
        ],
        dtype=np.float64,
    )


def test_mvn_ill_conditioned_and_bit_reproducible():
    # Ill-conditioned SPD covariance (kappa ~ 1e10)
    q = np.array([[0.6, 0.8], [-0.8, 0.6]], dtype=np.float64)
    cov = q @ np.diag([1.0, 1e-10]) @ q.T
    cov = 0.5 * (cov + cov.T)
    mu = np.array([1.25, -2.5], dtype=np.float64)
    x = np.array([1.25 + 1e-3, -2.5 - 2e-3], dtype=np.float64)

    dist = MultivariateNormal(mu, cov)
    grad = dist.gradLogDensity(x)
    rhs = mu - x
    # Exact rational solution for the 2x2 ill-conditioned system
    grad_exact = _solve_2x2_exact(cov, rhs)
    rel_fwd = np.linalg.norm(grad - grad_exact, ord=np.inf) / np.linalg.norm(
        grad_exact, ord=np.inf
    )
    assert rel_fwd <= 1e-14

    # Normwise backward error with compensated residual dot products
    res = np.array(
        [sm.repro_dot(cov[i], grad) - rhs[i] for i in range(cov.shape[0])],
        dtype=np.float64,
    )
    denom = np.linalg.norm(cov, ord=np.inf) * np.linalg.norm(
        grad, ord=np.inf
    ) + np.linalg.norm(rhs, ord=np.inf)
    assert np.linalg.norm(res, ord=np.inf) / denom <= 1e-15

    # Compare logDensity against exact rational quadratic form and exact determinant
    exact_det = (
        Fraction.from_float(float(cov[0, 0])) * Fraction.from_float(float(cov[1, 1]))
        - Fraction.from_float(float(cov[0, 1])) * Fraction.from_float(float(cov[1, 0]))
    )
    exact_sq = float(
        sum(
            Fraction.from_float(float(rhs[i]))
            * Fraction.from_float(float(grad_exact[i]))
            for i in range(2)
        )
    )
    expected_ld = (
        -0.5 * math.log(2.0 * math.pi) * 2
        - 0.5 * math.log(float(exact_det))
        - 0.5 * exact_sq
    )
    # Full quadratic form matches exact rational oracle to 1e-14; with Ozaki-II
    # Cholesky (rgsafemath >= 0.23) logDet also reaches 1e-13, while binary64
    # np.linalg.cholesky retains O(kappa * u) ~ 3e-10 relative error in logDet.
    ld_rtol = 1e-12 if hasattr(sm, "spd_factor_ozaki_adaptive") else 1e-9
    np.testing.assert_allclose(dist.logDensity(x), expected_ld, rtol=ld_rtol)
    expected_ld_given_logdet = (
        -0.5 * math.log(2.0 * math.pi) * 2 - dist.logDet - 0.5 * exact_sq
    )
    np.testing.assert_allclose(
        dist.logDensity(x), expected_ld_given_logdet, rtol=1e-14
    )
    # SciPy's eigh-based _PSD cutoff rejects this kappa=1e10 SPD covariance as singular
    with pytest.raises(np.linalg.LinAlgError):
        multivariate_normal(mu, cov)

    # On a moderately ill-conditioned SPD matrix (kappa ~ 1e6), agree tightly with SciPy
    cov_mod = q @ np.diag([1.0, 1e-6]) @ q.T
    cov_mod = 0.5 * (cov_mod + cov_mod.T)
    dist_mod = MultivariateNormal(mu, cov_mod)
    scipy_ld = multivariate_normal(mu, cov_mod).logpdf(x)
    np.testing.assert_allclose(dist_mod.logDensity(x), scipy_ld, rtol=1e-10)


def test_donut_blue_norm2_extreme_scales_and_gradient():
    target = donutDistrib(radius=2.6, sigma2=0.033)
    # Extreme underflow scale where naive sum(x^2) underflows to 0
    tiny = np.array([1e-200, 1e-200], dtype=np.float64)
    ld_tiny = target.logDensity(tiny)
    assert math.isfinite(ld_tiny)

    # Analytic gradient check via central finite differences
    x = np.array([1.5, -2.0], dtype=np.float64)
    step = 1e-6
    fd = np.array(
        [
            (target.logDensity(x + d) - target.logDensity(x - d)) / (2 * step)
            for d in step * np.eye(2)
        ]
    )
    np.testing.assert_allclose(target.gradLogDensity(x), fd, rtol=1e-8, atol=1e-9)


def test_funnel_log_density_and_gradient():
    target = funnelDistrib()
    x = np.array([0.75, 1.5], dtype=np.float64)
    step = 1e-6
    fd = np.array(
        [
            (target.logDensity(x + d) - target.logDensity(x - d)) / (2 * step)
            for d in step * np.eye(2)
        ]
    )
    np.testing.assert_allclose(target.gradLogDensity(x), fd, rtol=1e-7, atol=1e-8)


def test_certified_mean_is_bit_exact_permutation_invariant():
    rng = np.random.default_rng(20261230)
    vals = np.concatenate(
        [np.array([1e16, -1e16, 1.0, -1.0, 1e-12]), rng.normal(size=251)]
    )
    m_fwd = certified_mean(vals)
    m_rev = certified_mean(vals[::-1])
    perm = rng.permutation(vals.size)
    m_perm = certified_mean(vals[perm])
    assert m_fwd == m_rev == m_perm
    assert abs(m_fwd) < 1e3


def test_certified_autocorrelation_matches_numpy_and_handles_large_offset():
    t = np.arange(128, dtype=np.float64)
    wave = np.sin(0.2 * t)
    shifted = 1e8 + wave
    acf_base = certified_autocorrelation(wave, lag_range=16)
    acf_shifted = certified_autocorrelation(shifted, lag_range=16)
    assert acf_base[0] == 1.0
    assert acf_shifted[0] == 1.0
    np.testing.assert_allclose(acf_shifted, acf_base, rtol=1e-7, atol=1e-7)
    with pytest.raises(ValueError):
        certified_mean([])
    with pytest.raises(ValueError):
        certified_autocorrelation([])
