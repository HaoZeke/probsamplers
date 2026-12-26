"""Reference values for the Gaussian density and its spatial gradient."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from probsamplers.distributions.mvn import MultivariateNormal
from probsamplers.distributions.targets import rosenbrockBanana


@pytest.mark.parametrize(
    "mean, covariance, point",
    [
        ([0, 0], np.eye(2), [2, 0]),
        ([1.5], [[0.25]], [1.5]),
        ([1, -2], [[2, -0.75], [-0.75, 1]], [3.5, 0.25]),
        ([1, 2], [[1, 0.6], [0.6, 1]], [1, 2]),
        ([1, 2], [[1, 0.6], [0.6, 1]], 0.5),
    ],
)
def test_normal_density_and_score(mean, covariance, point):
    covariance = np.asarray(covariance)
    dist = MultivariateNormal(mean, covariance)
    x = np.broadcast_to(point, np.shape(mean))
    expected = multivariate_normal(mean, covariance).logpdf(x)
    score = np.linalg.solve(covariance, mean - x)

    np.testing.assert_allclose(dist.logDensity(point), expected, rtol=1e-13)
    np.testing.assert_allclose(
        dist.gradLogDensity(point), score, rtol=1e-13, atol=1e-14
    )


def test_banana_score_matches_log_density():
    target = rosenbrockBanana()
    x = np.array([1.25, -0.75])
    step = 1e-5
    slopes = [
        (target.logDensity(x + delta) - target.logDensity(x - delta))
        / (2 * step)
        for delta in step * np.eye(len(x))
    ]
    np.testing.assert_allclose(
        target.gradLogDensity(x), slopes, rtol=1e-9, atol=1e-10
    )
