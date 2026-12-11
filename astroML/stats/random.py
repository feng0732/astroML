"""
Statistics for astronomy
"""
import numpy as np
from scipy.stats.distributions import rv_continuous


def bivariate_normal(mu=[0, 0], sigma_1=1, sigma_2=1, alpha=0,
                     size=None, return_cov=False):
    """Sample points from a 2D normal distribution

    Parameters
    ----------
    mu : array-like (length 2)
        The mean of the distribution
    sigma_1 : float
        The unrotated x-axis width
    sigma_2 : float
        The unrotated y-axis width
    alpha : float
        The rotation counter-clockwise about the origin
    size : tuple of ints, optional
        Given a shape of, for example, ``(m,n,k)``, ``m*n*k`` samples are
        generated, and packed in an `m`-by-`n`-by-`k` arrangement.  Because
        each sample is `N`-dimensional, the output shape is ``(m,n,k,N)``.
        If no shape is specified, a single (`N`-D) sample is returned.
    return_cov : boolean, optional
        If True, return the computed covariance matrix.

    Returns
    -------
    out : ndarray
        The drawn samples, of shape *size*, if that was provided.  If not,
        the shape is ``(N,)``.

        In other words, each entry ``out[i,j,...,:]`` is an N-dimensional
        value drawn from the distribution.

    cov : ndarray
        The 2x2 covariance matrix.  Returned only if return_cov == True.

    Notes
    -----
    This function works by computing a covariance matrix from the inputs,
    and calling ``np.random.multivariate_normal()``.  If the covariance
    matrix is available, this function can be called directly.
    """
    # compute covariance matrix
    sigma_xx = ((sigma_1 * np.cos(alpha)) ** 2
                + (sigma_2 * np.sin(alpha)) ** 2)
    sigma_yy = ((sigma_1 * np.sin(alpha)) ** 2
                + (sigma_2 * np.cos(alpha)) ** 2)
    sigma_xy = (sigma_1 ** 2 - sigma_2 ** 2) * np.sin(alpha) * np.cos(alpha)

    cov = np.array([[sigma_xx, sigma_xy],
                    [sigma_xy, sigma_yy]])

    # draw points from the distribution
    x = np.random.multivariate_normal(mu, cov, size)

    if return_cov:
        return x, cov
    else:
        return x


# ----------------------------------------------------------------------
#  Define some new distributions based on rv_continuous
class trunc_exp_gen(rv_continuous):
    """A truncated positive exponential continuous random variable.

    The probability distribution is::

       p(x) ~ exp(k * x)   between a and b
            = 0            otherwise

    The arguments are (a, b, k)

    %(before_notes)s

    %(example)s

    """
    def _argcheck(self, a, b, k):
        self._const = k / (np.exp(k * b) - np.exp(k * a))
        return (a != b) and not np.isinf(k)

    def _pdf(self, x, a, b, k):
        pdf = self._const * np.exp(k * x)
        pdf[(x < a) | (x > b)] = 0
        return pdf

    def _rvs(self, a, b, k):
        y = np.random.random(self._size)
        return (1. / k) * np.log(1 + y * k / self._const)


trunc_exp = trunc_exp_gen(name="trunc_exp", shapes='a, b, k')


class linear_gen(rv_continuous):
    """A truncated linear continuous random variable.

    The probability density is a linear function on the finite interval
    ``[a, b]`` and zero outside it::

       p(x) = c * x + d   for a <= x <= b
            = 0           otherwise

    where ``c`` is the slope and the intercept ``d`` is fixed by the
    normalization ``integral_a^b p(x) dx = 1``::

       d = 1 / (b - a) - c * (a + b) / 2

    Because a density must be non-negative, both endpoints have to be
    non-negative, which restricts the slope to::

       |c| * (b - a) ** 2 <= 2

    Slopes outside this range describe a line that becomes negative on the
    interval, so no probability distribution exists and the parameters are
    rejected: ``pdf``/``cdf`` return ``nan`` and ``rvs`` raises a
    ``ValueError``.

    The distribution is most easily expressed in terms of the dimensionless
    fractional coordinate ``v = (x - a) / (b - a)`` and the dimensionless
    slope ``kappa = c * (b - a) ** 2`` (with ``-2 <= kappa <= 2``)::

       p(x) = (1 / (b - a)) * (1 + kappa * (v - 1 / 2))
       F(x) = v + (kappa / 2) * v * (v - 1)

    This dimensionless parameterization is what makes the distribution
    independent of the units of ``x``: expressing the same physical
    distribution in another unit only rescales the support through the
    standard ``loc`` and ``scale`` keywords (or, equivalently, replaces
    ``c`` by ``c / scale ** 2``), while the admissible range of the
    dimensionless slope and all statistical quantities stay identical.

    Parameters
    ----------
    a : float
        Lower bound of the support. Must be finite and smaller than ``b``.
    b : float
        Upper bound of the support. Must be finite and larger than ``a``.
    c : float
        Slope of the density. It must be finite and satisfy
        ``abs(c) * (b - a) ** 2 <= 2`` so that the density is non-negative
        on the whole interval. ``c = 0`` gives the uniform distribution on
        ``[a, b]``; the boundary values give triangular distributions.

    %(before_notes)s

    %(example)s

    """
    def _argcheck(self, a, b, c):
        finite = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
        width_ok = b > a
        # the density is non-negative on [a, b] iff |c|(b-a)^2 <= 2
        with np.errstate(invalid="ignore"):
            slope_ok = np.abs(c) * (b - a) ** 2 <= 2.0 * (1.0 + 1e-12)
        return finite & width_ok & slope_ok

    def _get_support(self, *args, **kwargs):
        a, b, c = args
        return a, b

    def _pdf(self, x, a, b, c):
        width = b - a
        v = (x - a) / width
        kappa = c * width * width
        return (1.0 + kappa * (v - 0.5)) / width

    def _cdf(self, x, a, b, c):
        width = b - a
        v = (x - a) / width
        kappa = c * width * width
        return v + 0.5 * kappa * v * (v - 1.0)

    def _ppf(self, q, a, b, c):
        width = b - a
        kappa = c * width * width

        # Near the uniform limit the quadratic formula below suffers from
        # catastrophic cancellation; use the exact first-order expansion in
        # kappa (the omitted term is O(kappa^2)).
        small_slope = np.abs(kappa) <= 1e-12
        v_uniform = q - 0.5 * kappa * q * (q - 1.0)

        # Invert F(v) = (kappa/2) v^2 + (1 - kappa/2) v - q = 0.
        # The root in [0, 1] is the one with the plus sign in front of the
        # square root for both signs of kappa.
        A = 0.5 * kappa
        B = 1.0 - 0.5 * kappa
        discriminant = np.maximum(B * B + 2.0 * kappa * q, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            v_general = (-B + np.sqrt(discriminant)) / (2.0 * A)

        v = np.where(small_slope, v_uniform, v_general)
        # guard against rounding pushing a quantile outside the support
        v = np.clip(v, 0.0, 1.0)
        return a + width * v


linear = linear_gen(name="linear", shapes='a, b, c')
