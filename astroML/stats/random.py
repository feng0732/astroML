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

#: Dimensionless slope ``Z = k * (b - a)`` below which the Taylor
#: expansion of ``expm1(Z) / Z`` is used.  The series makes the
#: ``k -> 0`` (uniform) limit exact to far better than 1e-9 and avoids
#: any cancellation when the two endpoint exponentials are nearly equal.
_TRUNC_EXP_SMALL_Z = 1.0e-3

#: Largest argument for which ``np.exp`` / ``np.expm1`` is evaluated
#: directly.  Above this the endpoint-factorized forms are used so that
#: very large slopes (or supports shifted far from the origin) cannot
#: overflow.
_TRUNC_EXP_EXP_SAFE = 700.0

#: For ``|Z|`` at or above this value the original direct expression
#: ``k * exp(k*x) / (exp(k*b) - exp(k*a))`` is numerically
#: well-conditioned (cancellation error << 1e-9), so the historical
#: arithmetic is retained bit-for-bit for backward compatibility.
_TRUNC_EXP_CLASSIC_Z = 1.0e-2


def _expm1_over_z_series(z):
    """Stable evaluation of ``expm1(z) / z`` with value 1 at ``z = 0``.

    The ratio is the Taylor series
    ``1 + z/2! + z**2/3! + ...`` evaluated with Horner's rule.  For
    ``|z| <= _TRUNC_EXP_SMALL_Z`` the omitted terms are below machine
    precision.
    """
    return 1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0
                        + z * (1.0 / 120.0 + z * (1.0 / 720.0
                        + z * (1.0 / 5040.0 + z / 40320.0))))))


def _trunc_exp_pdf_value(x, a, b, k):
    """Numerically stable PDF of the truncated exponential.

    The normalized density on ``[a, b]`` is

        p(x) = k * exp(k*(x - a)) / expm1(k*(b - a))

    with the continuous limit ``p(x) = 1 / (b - a)`` at ``k = 0``.

    Everything is expressed in coordinates relative to the interval and
    the endpoint where the density is largest, so the result is invariant
    under translating ``[a, b]`` and all exponential arguments stay
    non-positive in the general (large-slope) form.
    """
    x = np.asarray(x, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    k = np.asarray(k, dtype=float)

    length = b - a
    z = k * length
    abs_k = np.abs(k)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # k == 0 is the uniform distribution on [a, b].
        p_uniform = 1.0 / length

        # Small-slope series path in dimensionless coordinate
        # u = (x - a) / (b - a).  With S(Z) = expm1(Z) / Z:
        #   p = (1/L) * Z*exp(Z*u) / expm1(Z)
        #     = (1/L) * exp(Z*u) / S(Z)
        u = (x - a) / length
        s_z = _expm1_over_z_series(z)
        p_series = (1.0 / length) * np.exp(z * u) / s_z

        # General endpoint-factorized form, stable for every finite k:
        #   k >= 0: p = k     * exp(-k     * (b - x)) / (1 - exp(-k L))
        #   k <  0: p = |k|   * exp(-|k|   * (x - a)) / (1 - exp(-|k| L))
        # where the denominator is computed as ``-expm1(-|k| L)``.
        distance_to_mode_endpoint = np.where(k >= 0.0, b - x, x - a)
        normalization = -np.expm1(-abs_k * length)
        p_endpoint = abs_k * np.exp(-abs_k * distance_to_mode_endpoint) / normalization

        p_stable = np.where(np.abs(z) < _TRUNC_EXP_SMALL_Z,
                            p_series, p_endpoint)
        p_stable = np.where(k == 0.0, p_uniform, p_stable)

        # Historical direct expression.  It is only used where the
        # endpoint exponentials cannot cancel badly and cannot overflow;
        # there it reproduces the original implementation exactly.
        classic_well_conditioned = (
            (k != 0.0)
            & (np.abs(z) >= _TRUNC_EXP_CLASSIC_Z)
            & (np.abs(k * a) <= _TRUNC_EXP_EXP_SAFE)
            & (np.abs(k * b) <= _TRUNC_EXP_EXP_SAFE)
        )
        const_classic = k / (np.exp(k * b) - np.exp(k * a))
        p_classic = const_classic * np.exp(k * x)

        p = np.where(classic_well_conditioned, p_classic, p_stable)

        inside = (x >= a) & (x <= b)
        return np.where(inside, p, 0.0)


def _trunc_exp_cdf_value(x, a, b, k):
    """Numerically stable CDF of the truncated exponential.

    For ``a <= x <= b``::

        F(x) = expm1(k*(x - a)) / expm1(k*(b - a))

    with the continuous limit ``F(x) = (x - a) / (b - a)`` at ``k = 0``.
    Values outside ``[a, b]`` are ``0`` below ``a`` and ``1`` above ``b``.
    """
    x = np.asarray(x, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    k = np.asarray(k, dtype=float)

    length = b - a
    z = k * length

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        u = (x - a) / length
        s_z = _expm1_over_z_series(z)

        # Small-slope series: F = u * S(Z*u) / S(Z), exact at Z = 0.
        f_series = u * _expm1_over_z_series(z * u) / s_z

        # Direct expm1 ratio: cancellation-free for small Z and safe for
        # |Z| below the exp overflow threshold (covers negative Z too,
        # whose arguments are always non-positive).
        f_expm1 = np.expm1(z * u) / np.expm1(z)

        # Very large positive slope: factor the right endpoint out so no
        # exponential overflows:
        #   F = (exp(-k*(b-x)) - exp(-Z)) / (1 - exp(-Z)).
        distance_to_b = b - x
        f_large_positive = ((np.exp(-k * distance_to_b) - np.exp(-z))
                            / (-np.expm1(-z)))

        f_inside = np.where(np.abs(z) < _TRUNC_EXP_SMALL_Z,
                            f_series,
                            np.where(z > _TRUNC_EXP_EXP_SAFE,
                                     f_large_positive, f_expm1))

        return np.where(x <= a, 0.0,
                        np.where(x >= b, 1.0, f_inside))


def _trunc_exp_ppf_value(q, a, b, k):
    """Stable inverse CDF (quantile) of the truncated exponential.

    The formulas invert the stable CDF above using ``log1p`` and the
    endpoint factorization, so the result is finite and stays within
    ``[a, b]`` for every valid parameter set, including ``k = 0``.
    """
    q = np.asarray(q, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    k = np.asarray(k, dtype=float)

    length = b - a
    abs_z = np.abs(k * length)
    # 1 - exp(-|k| L), computed without cancellation.
    denominator = -np.expm1(-abs_z)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # k == 0: uniform quantile.
        x_uniform = a + length * q

        # k > 0: x = b + log1p(-(1-q) * D) / k
        x_positive_k = b + np.log1p(-(1.0 - q) * denominator) / k

        # k < 0: x = a - log1p(-q * D) / (-k)
        x_negative_k = a - np.log1p(-q * denominator) / (-k)

        x = np.where(k > 0.0, x_positive_k,
                     np.where(k < 0.0, x_negative_k, x_uniform))

        # Guard against any last-bit excursion at extreme parameters.
        return np.clip(x, a, b)


class trunc_exp_gen(rv_continuous):
    """A truncated positive exponential continuous random variable.

    The probability distribution is::

       p(x) ~ exp(k * x)   between a and b
            = 0            otherwise

    The arguments are (a, b, k).  The normalized density is
    ``k * exp(k*(x-a)) / expm1(k*(b-a))`` on ``[a, b]``; at ``k = 0``
    it continuously becomes the uniform distribution on ``[a, b]``.
    The PDF, CDF, PPF and random variates all use the same stable
    parameterization, so they describe one normalized distribution.

    %(before_notes)s

    %(example)s

    """
    def _argcheck(self, a, b, k):
        # A valid finite interval has a < b and a finite slope k (k = 0
        # is the uniform limit and is explicitly supported).
        return (np.asarray(a) < np.asarray(b)) & np.isfinite(np.asarray(k))

    def _get_support(self, a, b, k):
        return a, b

    def _pdf(self, x, a, b, k):
        return _trunc_exp_pdf_value(x, a, b, k)

    def _cdf(self, x, a, b, k):
        return _trunc_exp_cdf_value(x, a, b, k)

    def _ppf(self, q, a, b, k):
        return _trunc_exp_ppf_value(q, a, b, k)


trunc_exp = trunc_exp_gen(name="trunc_exp", shapes='a, b, k')


class linear_gen(rv_continuous):
    """A truncated positive exponential continuous random variable.

    The probability distribution is::

       p(x) ~ c * x + d   between a and b
            = 0             otherwise

    The arguments are (a, b, c).  d is set by the normalization

    %(before_notes)s

    %(example)s

    """
    def _argcheck(self, a, b, c):
        return (a != b) and not np.isinf(c)

    def _pdf(self, x, a, b, c):
        d = 1. / (b - a) - 0.5 * c * (b + a)
        pdf = c * x + d
        pdf[(x < a) | (x > b)] = 0
        return pdf

    def _rvs(self, a, b, c):
        mu = 0.5 * (a + b)
        W = (b - a)

        x0 = 1. / c / W - mu
        r = np.random.random(self._size)
        return -x0 + np.sqrt(2. * r / c + a * a
                             + 2. * a * x0 + x0 * x0)


linear = linear_gen(name="linear", shapes='a, b, c')
