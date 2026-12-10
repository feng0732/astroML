import pytest
import numpy as np
from numpy.testing import (assert_array_almost_equal, assert_array_equal,
                           assert_allclose)
from astroML.stats import (mean_sigma, median_sigmaG, sigmaG,
                           fit_bivariate_normal)
from astroML.stats.random import bivariate_normal, trunc_exp, linear


# ---------------------------------------------------------------------------
#  Check that mean_sigma() returns the same values as np.mean() and np.std()
@pytest.mark.parametrize("a_shape", [(4, ), (4, 5), (4, 5, 6)])
@pytest.mark.parametrize("axis", [None, 0])
@pytest.mark.parametrize("ddof", [0, 1])
def test_mean_sigma(a_shape, axis, ddof):
    np.random.seed(0)

    a = np.random.random(a_shape)
    mu1, sigma1 = mean_sigma(a, axis=axis,
                             ddof=ddof)

    mu2 = np.mean(a, axis=axis)
    sigma2 = np.std(a, axis=axis, ddof=ddof)

    assert_array_almost_equal(mu1, mu2)
    assert_array_almost_equal(sigma1, sigma2)


# ---------------------------------------------------------------------------
#  Check that the keepdims argument works as expected
#   we'll later compare median_sigmaG to these results, so that
#   is effectively tested as well.
@pytest.mark.parametrize("axis", [None, 0, 1, 2])
def test_mean_sigma_keepdims(axis):
    np.random.seed(0)
    a = np.random.random((4, 5, 6))
    mu1, sigma1 = mean_sigma(a, axis, keepdims=False)
    mu2, sigma2 = mean_sigma(a, axis, keepdims=True)

    assert_array_equal(mu1.ravel(), mu2.ravel())
    assert_array_equal(sigma1.ravel(), sigma2.ravel())

    assert_array_equal(np.broadcast(a, mu2).shape, a.shape)
    assert_array_equal(np.broadcast(a, sigma2).shape, a.shape)


# ---------------------------------------------------------------------------
#  Check that median_sigmaG matches the values computed using np.percentile
#  and np.median
@pytest.mark.parametrize("axis", [None, 0, 1, 2])
def test_median_sigmaG(axis):
    np.random.seed(0)
    a = np.random.random((20, 40, 60))

    from scipy.special import erfinv
    factor = 1. / (2 * np.sqrt(2) * erfinv(0.5))

    med1, sigmaG1 = median_sigmaG(a, axis=axis)
    med2 = np.median(a, axis=axis)
    q25, q75 = np.percentile(a, [25, 75], axis=axis)
    sigmaG2 = factor * (q75 - q25)

    assert_array_almost_equal(med1, med2)
    assert_array_almost_equal(sigmaG1, sigmaG2)


@pytest.mark.parametrize("axis", [None, 0, 1, 2])
def test_sigmaG(axis):
    np.random.seed(0)
    a = np.random.random((20, 40, 60))

    from scipy.special import erfinv
    factor = 1. / (2 * np.sqrt(2) * erfinv(0.5))

    sigmaG1 = sigmaG(a, axis=axis)
    q25, q75 = np.percentile(a, [25, 75], axis=axis)
    sigmaG2 = factor * (q75 - q25)

    assert_array_almost_equal(sigmaG1, sigmaG2)


# ---------------------------------------------------------------------------
#  Check that median_sigmaG() is a good approximation of mean_sigma()
#  for normally-distributed data.
@pytest.mark.parametrize('axis', [None, 1])
@pytest.mark.parametrize('keepdims', [True, False])
def test_median_sigmaG_approx(axis, keepdims, atol=0.02):
    np.random.seed(0)
    a = np.random.normal(0, 1, size=(10, 10000))

    med, sigmaG = median_sigmaG(a, axis=axis, keepdims=keepdims)
    mu, sigma = mean_sigma(a, axis=axis, ddof=1, keepdims=keepdims)

    assert_allclose(med, mu, atol=atol)
    assert_allclose(sigmaG, sigma, atol=atol)


# ---------------------------------------------------------------------------
#  Check the bivariate normal fit

@pytest.mark.parametrize("alpha", np.linspace(-np.pi / 2, np.pi / 2, 7))
def test_fit_bivariate_normal(alpha):
    mu = [10, 10]

    sigma1 = 2.0
    sigma2 = 1.0
    N = 1000

    # poisson stats
    rtol = 2 * np.sqrt(N) / N

    x, y = bivariate_normal(mu, sigma1, sigma2, alpha, N).T
    mu_fit, sigma1_fit, sigma2_fit, alpha_fit = fit_bivariate_normal(x, y)

    if alpha_fit > np.pi / 2:
        alpha_fit -= np.pi
    elif alpha_fit < -np.pi / 2:
        alpha_fit += np.pi

    # Circular degeneracy in alpha: test sin(2*alpha) instead
    assert_allclose(np.sin(2 * alpha_fit), np.sin(2 * alpha), atol=2 * rtol)
    assert_allclose(mu, mu_fit, rtol=rtol)
    assert_allclose(sigma1_fit, sigma1, rtol=rtol)
    assert_allclose(sigma2_fit, sigma2, rtol=rtol)


def _elongated_cloud(sigma1, sigma2, alpha, theta=0.0):
    """Deterministic 4-point cloud with exactly zero mean and known
    population standard deviations sigma1, sigma2 along axes at angle
    alpha + theta in the lab frame."""
    c, s = np.cos(alpha), np.sin(alpha)
    # the four points +/-p1, +/-p2 have std |p| / sqrt(2)
    p1 = np.array([np.sqrt(2) * sigma1 * c, np.sqrt(2) * sigma1 * s])
    p2 = np.array([-np.sqrt(2) * sigma2 * s, np.sqrt(2) * sigma2 * c])
    X = np.array([p1, -p1, p2, -p2])
    if theta:
        R = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta), np.cos(theta)]])
        X = X @ R.T
    return X[:, 0], X[:, 1]


# A ten-billion-fold eigenvalue contrast (1e9 in axis scales) must not
# collapse the minor axis, and the result must be independent of the
# orientation of the coordinate axes.
@pytest.mark.parametrize("alpha", np.linspace(-np.pi / 2, np.pi / 2, 7))
@pytest.mark.parametrize("theta", [0.0, 0.41, -0.93])
def test_fit_bivariate_normal_elongated(alpha, theta):
    sigma1, sigma2 = 1.0, 1e-9
    x, y = _elongated_cloud(sigma1, sigma2, alpha, theta)

    mu_fit, sigma1_fit, sigma2_fit, alpha_fit = fit_bivariate_normal(x, y)

    # relative error of both axes well below one part in ten million
    assert_allclose(mu_fit, [0.0, 0.0], atol=1e-15)
    assert_allclose(sigma1_fit, sigma1, rtol=1e-7)
    assert_allclose(sigma2_fit, sigma2, rtol=1e-7)

    expected_angle = (alpha + theta) % np.pi
    if expected_angle > np.pi / 2:
        expected_angle -= np.pi
    assert_allclose(np.sin(2 * alpha_fit),
                    np.sin(2 * expected_angle), atol=1e-12)


@pytest.mark.parametrize("alpha", np.linspace(-np.pi / 2, np.pi / 2, 5))
@pytest.mark.parametrize("theta", [0.0, 0.6])
def test_fit_bivariate_normal_rotation_invariant(alpha, theta):
    # ordinary estimates describe the same geometry in any coordinate frame
    rng = np.random.default_rng(0)
    N = 5000
    ratio = 1e6
    t = rng.normal(size=N)
    u = rng.normal(size=N) / ratio
    x = np.cos(alpha) * t - np.sin(alpha) * u
    y = np.sin(alpha) * t + np.cos(alpha) * u

    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]])
    xr, yr = R @ np.vstack([x, y])

    fit0 = fit_bivariate_normal(x, y)
    fit1 = fit_bivariate_normal(xr, yr)

    assert_allclose(fit0[1], fit1[1], rtol=1e-12)
    assert_allclose(fit0[2], fit1[2], rtol=1e-12)
    assert_allclose(np.sin(2 * fit0[3]), np.sin(2 * (fit1[3] - theta)),
                    atol=1e-12)


def test_fit_bivariate_normal_collinear():
    # genuinely collinear samples are allowed to degenerate: the second
    # axis must be exactly zero and carry no NaN from sqrt(negative)
    x, y = _elongated_cloud(1.0, 0.0, 0.7, theta=0.23)
    mu_fit, sigma1_fit, sigma2_fit, alpha_fit = fit_bivariate_normal(x, y)

    assert_allclose(mu_fit, [0.0, 0.0], atol=1e-15)
    assert_allclose(sigma1_fit, 1.0, rtol=1e-14)
    assert sigma2_fit == 0.0
    assert np.isfinite(alpha_fit)
    assert_allclose(np.sin(2 * alpha_fit), np.sin(2 * 0.93), atol=1e-14)

    # same degeneracy for collinear data aligned with a coordinate axis
    z = np.linspace(-3.0, 3.0, 101)
    _, s1, s2, _ = fit_bivariate_normal(z, np.zeros_like(z))
    assert s2 == 0.0 and s1 > 0
    _, s1, s2, _ = fit_bivariate_normal(np.zeros_like(z), z)
    assert s2 == 0.0 and s1 > 0


def test_fit_bivariate_normal_robust_numerics():
    # the robust rank-based statistics keep their meaning; here we only check
    # that the stable eigendecomposition reproduces the fitted covariance and
    # stays self-consistent where the old trace-minus-discriminant formula
    # underflows the minor axis
    rng = np.random.default_rng(3)
    N = 100000
    alpha = 0.7
    t = rng.normal(size=N)
    u = rng.normal(size=N) / 1e5
    x = np.cos(alpha) * t - np.sin(alpha) * u
    y = np.sin(alpha) * t + np.cos(alpha) * u

    mu, s1, s2, ang = fit_bivariate_normal(x, y, robust=True)
    assert np.isfinite([s1, s2, ang]).all()
    assert s1 >= s2 >= 0.0

    # fitted axes and angle must rebuild the rank-based covariance matrix
    from astroML.stats import median_sigmaG
    med_x, sGx = median_sigmaG(x)
    med_y, sGy = median_sigmaG(y)
    sx, sy = 2 * sGx, 2 * sGy
    uv = np.vstack([(x / sx + y / sy) / np.sqrt(2),
                    (x / sx - y / sy) / np.sqrt(2)])
    sGu = median_sigmaG(uv[0])[1]
    sGv = median_sigmaG(uv[1])[1]
    r_xy = (sGu ** 2 - sGv ** 2) / (sGu ** 2 + sGv ** 2)
    sxy = r_xy * sGx * sGy
    C = np.array([[sGx ** 2, sxy], [sxy, sGy ** 2]])

    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s], [s, c]])
    C_rebuilt = R @ np.diag([s1 ** 2, s2 ** 2]) @ R.T
    assert_allclose(C_rebuilt, C, rtol=1e-10, atol=1e-12)

    # truly collinear robust data degenerate cleanly as well
    z = rng.normal(size=N)
    _, s1c, s2c, angc = fit_bivariate_normal(z, z, robust=True)
    assert s2c == 0.0 and np.isfinite(angc) and s1c > 0


def test_eigh2x2_stable_matches_numpy():
    from astroML.stats._point_statistics import _eigh2x2
    rng = np.random.default_rng(4)
    for _ in range(50):
        A = rng.normal(size=(2, 2))
        C = A @ A.T
        w = np.linalg.eigvalsh(C)
        l1, l2, alpha = _eigh2x2(C)
        assert_allclose(l1, w[1], rtol=1e-12)
        assert_allclose(l2, w[0], rtol=1e-12, atol=1e-15)
        # eigenvector at angle alpha must belong to the largest eigenvalue
        v = np.array([np.cos(alpha), np.sin(alpha)])
        assert_allclose(C @ v, l1 * v, rtol=1e-10, atol=1e-12)

    # negative roundoff in a rank-one matrix must be clamped, not NaN
    C_rankone = np.array([[1.0, 1.0], [1.0, 1.0]])
    l1, l2, _ = _eigh2x2(C_rankone)
    assert_allclose(l1, 2.0)
    assert l2 == 0.0


# ------------------------------------------------------
#  Check truncated exponential and linear functions
def test_trunc_exp():
    x = np.linspace(0, 10, 100)
    k = 0.25
    xlim = [3, 5]
    # replaced with from astroML.stats.random import trunc_exp
    # trunc_exp = trunc_exp_gen(name="trunc_exp", shapes='a, b, k')
    myfunc = trunc_exp(xlim[0], xlim[1], k)
    y = myfunc.pdf(x)
    zeros = np.zeros(len(y))

    # Test that the function is zero outside of defined limits
    assert_array_equal(y[x < xlim[0]], zeros[x < xlim[0]])
    assert_array_equal(y[x > xlim[1]], zeros[x > xlim[1]])
    inlims = (x < xlim[1]) & (x > xlim[0])
    C = k / (np.exp(k * xlim[1]) - np.exp(k * xlim[0]))

    # Test that within defined limits, function is exponential
    assert_array_equal(y[inlims], C*np.exp(k * x[inlims]))

    # Test that the PDF integrates to just about 1
    dx = x[1] - x[0]
    integral = np.sum(y * dx)
    assert np.round(integral, 1) == 1


# Check the linear generator
def test_linear_gen():
    x = np.linspace(-10, 10, 200)
    c = -0.5
    xlim = [-2.4, 6.]
    # replaced with from astroML.stats.random import linear
    # linear = linear_gen(name="linear", shapes="a, b, c")
    y = linear.pdf(x, xlim[0], xlim[1], c)
    zeros = np.zeros(len(y))

    # Test that the function is zero outside of defined limits
    assert_array_equal(y[x < xlim[0]], zeros[x < xlim[0]])
    assert_array_equal(y[x > xlim[1]], zeros[x > xlim[1]])
    inlims = (x < xlim[1]) & (x > xlim[0])
    d = 1. / (xlim[1] - xlim[0]) - 0.5 * c * (xlim[1] + xlim[0])
    inlims = (x < xlim[1]) & (x > xlim[0])

    # Test that within defined limits, function is linear
    assert_array_equal(y[inlims], c*x[inlims] + d)

    # Test that the PDF integrates to about 1
    dx = x[1] - x[0]
    integral = np.sum(y * dx)
    assert np.round(integral, 1) == 1
