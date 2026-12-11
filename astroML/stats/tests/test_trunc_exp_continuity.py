"""Regression tests for the finite-interval exponential (``trunc_exp``).

The distribution on ``[a, b]`` has normalized density

    p(x) = k * exp(k * (x - a)) / expm1(k * (b - a))

and CDF

    F(x) = expm1(k * (x - a)) / expm1(k * (b - a)),

both of which tend continuously to the uniform law ``1 / (b - a)`` /
``(x - a) / (b - a)`` as ``k -> 0``.

These tests cover the former NaN-at-``k = 0`` failure, the cancellation
of the endpoint exponentials for small ``|k|``, agreement of pdf, cdf,
ppf and rvs with one normalized distribution, invariance under translating
the support, and the original calling conventions.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from astroML.stats.random import trunc_exp, trunc_exp_gen

#: Required absolute accuracy for density and CDF (task specification).
ABS_TOL = 1e-9

_LD = np.longdouble


def _reference_pdf(x, a, b, k):
    """High-precision (80-bit where available) analytic PDF."""
    x = np.asarray(x, dtype=_LD)
    a, b, k = _LD(a), _LD(b), _LD(k)
    length = b - a
    if k == 0:
        pdf = _LD(1.0) / length
    else:
        pdf = k * np.exp(k * (x - a)) / np.expm1(k * length)
    out = np.where((x >= a) & (x <= b), pdf, _LD(0.0))
    return np.asarray(out, dtype=np.float64)


def _reference_cdf(x, a, b, k):
    """High-precision analytic CDF."""
    x = np.asarray(x, dtype=_LD)
    a, b, k = _LD(a), _LD(b), _LD(k)
    length = b - a
    if k == 0:
        cdf = (x - a) / length
    else:
        cdf = np.expm1(k * (x - a)) / np.expm1(k * length)
    out = np.where(x <= a, _LD(0.0), np.where(x >= b, _LD(1.0), cdf))
    return np.asarray(out, dtype=np.float64)


_INTERVALS = [(0.0, 1.0), (3.0, 5.0), (0.0, 2.0), (-2.0, 6.0),
              (100.0, 102.0), (1000.0, 1001.0)]
_SLOPES = [0.0, 1e-12, 1e-8, 1e-6, 1e-3, 0.01, 0.25, 0.5, 1.0, 8.0,
           -0.25, -1.0, -8.0]


@pytest.mark.parametrize("a, b", _INTERVALS)
@pytest.mark.parametrize("k", _SLOPES)
def test_pdf_cdf_match_high_precision_reference(a, b, k):
    length = b - a
    x = np.concatenate([
        [a - length, a - 1e-6 * length],
        np.linspace(a, b, 201),
        [b + 1e-6 * length, b + length],
    ])
    pdf_err = np.max(np.abs(trunc_exp.pdf(x, a, b, k)
                            - _reference_pdf(x, a, b, k)))
    cdf_err = np.max(np.abs(trunc_exp.cdf(x, a, b, k)
                            - _reference_cdf(x, a, b, k)))
    assert pdf_err <= ABS_TOL, f"pdf error {pdf_err:.3e} for {(a, b, k)}"
    assert cdf_err <= ABS_TOL, f"cdf error {cdf_err:.3e} for {(a, b, k)}"


def test_zero_slope_is_uniform():
    x = np.linspace(-1.0, 2.0, 501)
    pdf = trunc_exp.pdf(x, 0.0, 1.0, 0.0)
    cdf = trunc_exp.cdf(x, 0.0, 1.0, 0.0)
    assert np.isfinite(pdf).all() and np.isfinite(cdf).all()
    inside = (x >= 0.0) & (x <= 1.0)
    assert_allclose(pdf[inside], np.ones(inside.sum()), atol=1e-15)
    np.testing.assert_array_equal(pdf[(x < 0.0) | (x > 1.0)], 0.0)
    assert_allclose(cdf, np.clip(x, 0.0, 1.0), atol=1e-15)
    assert_allclose(trunc_exp.ppf(np.linspace(0, 1, 11), 0.0, 1.0, 0.0),
                    np.linspace(0, 1, 11), atol=1e-14)


def test_zero_slope_shifted_interval_uniform():
    a, b = 1000.0, 1001.0
    x = np.linspace(a, b, 50)
    assert_allclose(trunc_exp.pdf(x, a, b, 0.0), np.ones_like(x), atol=1e-15)
    sample = trunc_exp.rvs(a, b, 0.0, size=200000, random_state=0)
    assert np.isfinite(sample).all()
    assert sample.min() >= a and sample.max() <= b
    assert abs(sample.mean() - 1000.5) < 0.01
    assert abs(sample.std() - 1.0 / np.sqrt(12.0)) < 0.01


@pytest.mark.parametrize("a, b, k", [(0.0, 1.0, 0.25), (3.0, 5.0, 0.25),
                                      (0.0, 1.0, 0.0), (0.0, 1.0, -2.0),
                                      (1000.0, 1002.0, 0.25),
                                      (0.0, 1.0, 1e-10), (0.0, 1.0, 8.0)])
def test_cdf_ppf_roundtrip(a, b, k):
    q = np.linspace(1e-6, 1 - 1e-6, 200)
    x = trunc_exp.ppf(q, a, b, k)
    assert np.isfinite(x).all()
    assert x.min() >= a and x.max() <= b
    assert_allclose(trunc_exp.cdf(x, a, b, k), q, atol=1e-10)

    xx = np.linspace(a + 1e-10 * (b - a), b - 1e-10 * (b - a), 200)
    back = trunc_exp.ppf(trunc_exp.cdf(xx, a, b, k), a, b, k)
    assert_allclose(back, xx, rtol=1e-10, atol=1e-10 * (b - a))


@pytest.mark.parametrize("a, b, k", [(0.0, 1.0, 0.25), (3.0, 5.0, 0.25),
                                      (0.0, 1.0, -2.0), (1000.0, 1001.0, 0.25),
                                      (0.0, 1.0, 0.0), (0.0, 1.0, 1e-8),
                                      (0.0, 1.0, 12.0)])
def test_rvs_finite_supported_and_consistent(a, b, k):
    size = 200000
    sample = trunc_exp.rvs(a, b, k, size=size, random_state=123)
    assert sample.shape == (size,)
    assert np.isfinite(sample).all()
    assert sample.min() >= a and sample.max() <= b

    # The sampled law must agree with the analytic CDF at sample quantiles.
    qs = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    empirical_quantiles = np.quantile(sample, qs)
    cdf_at_quantiles = trunc_exp.cdf(empirical_quantiles, a, b, k)
    assert np.max(np.abs(cdf_at_quantiles - qs)) < 0.02

    # Large-sample mean matches the analytic truncated-exponential mean
    # in shifted coordinates, evaluated in longdouble so the k -> 0
    # cancellation is harmless:
    #   E[x] = a + L * exp(Z) / expm1(Z) - 1/k,  Z = k * L.
    a_ld, b_ld, k_ld = _LD(a), _LD(b), _LD(k)
    length_ld = b_ld - a_ld
    if k == 0:
        analytic_mean = float(a_ld + length_ld / 2.0)
    else:
        z_ld = k_ld * length_ld
        mean_offset = length_ld * np.exp(z_ld) / np.expm1(z_ld) - 1.0 / k_ld
        analytic_mean = float(a_ld + mean_offset)
    assert abs(sample.mean() - analytic_mean) < 0.02


def test_rvs_random_state_and_generator():
    s1 = trunc_exp.rvs(0.0, 1.0, 0.25, size=100, random_state=42)
    s2 = trunc_exp.rvs(0.0, 1.0, 0.25, size=100, random_state=42)
    np.testing.assert_array_equal(s1, s2)

    rng = np.random.default_rng(7)
    s3 = trunc_exp.rvs(0.0, 1.0, 0.0, size=100, random_state=rng)
    assert np.isfinite(s3).all() and s3.min() >= 0.0 and s3.max() <= 1.0

    # No size argument -> a single scalar variate.
    assert np.isscalar(trunc_exp.rvs(0.0, 1.0, 0.25, random_state=0))


def test_translation_invariance():
    shift = 12345.6789
    a0, b0, k = 0.5, 2.5, 0.37
    x0 = np.linspace(a0 - 0.2, b0 + 0.2, 300)

    pdf0 = trunc_exp.pdf(x0, a0, b0, k)
    pdf_t = trunc_exp.pdf(x0 + shift, a0 + shift, b0 + shift, k)
    assert_allclose(pdf0, pdf_t, atol=1e-12)

    cdf0 = trunc_exp.cdf(x0, a0, b0, k)
    cdf_t = trunc_exp.cdf(x0 + shift, a0 + shift, b0 + shift, k)
    assert_allclose(cdf0, cdf_t, atol=1e-12)

    s0 = trunc_exp.rvs(a0, b0, k, size=100000, random_state=11)
    st = trunc_exp.rvs(a0 + shift, b0 + shift, k, size=100000,
                       random_state=11)
    coord0 = (s0 - a0) / (b0 - a0)
    coord_t = (st - (a0 + shift)) / (b0 - a0)
    assert_allclose(coord0, coord_t, atol=1e-12)


def test_original_call_conventions():
    x = np.linspace(0.0, 10.0, 100)

    # Direct call-style with positional and keyword shape arguments.
    y1 = trunc_exp.pdf(x, 3.0, 5.0, 0.25)
    y2 = trunc_exp.pdf(x, a=3.0, b=5.0, k=0.25)
    np.testing.assert_array_equal(y1, y2)

    # Frozen distribution created with the original ``trunc_exp(a, b, k)``.
    frozen = trunc_exp(3.0, 5.0, 0.25)
    yf = frozen.pdf(x)
    np.testing.assert_array_equal(yf, y1)
    assert np.isfinite(frozen.cdf(x)).all()
    sample = frozen.rvs(size=1000, random_state=0)
    assert np.isfinite(sample).all()
    assert sample.min() >= 3.0 and sample.max() <= 5.0

    # Scalar inputs return scalar results.
    assert np.ndim(trunc_exp.pdf(0.5, 0.0, 1.0, 0.0)) == 0
    assert abs(float(trunc_exp.cdf(0.5, 0.0, 1.0, 0.0)) - 0.5) < 1e-15

    # The generator class remains directly usable.
    dist = trunc_exp_gen(name="trunc_exp", shapes="a, b, k")
    assert_allclose(dist.pdf(np.array([0.25, 0.75]), 0.0, 1.0, 0.0),
                    [1.0, 1.0], atol=1e-15)


@pytest.mark.parametrize("a, b, k", [(0.0, 1.0, 1e300),
                                      (0.0, 1.0, 1e3),
                                      (1.0e6, 1.0e6 + 1.0, 0.25),
                                      (-1.0e6, -1.0e6 + 1.0, -0.25),
                                      (0.0, 1.0e-6, 0.0),
                                      (0.0, 1.0e-6, 1.0)])
def test_extreme_but_valid_parameters(a, b, k):
    x = np.linspace(a, b, 200)
    pdf = trunc_exp.pdf(x, a, b, k)
    cdf = trunc_exp.cdf(x, a, b, k)
    sample = trunc_exp.rvs(a, b, k, size=5000, random_state=3)
    assert np.isfinite(pdf).all()
    assert np.isfinite(cdf).all()
    assert np.all((cdf >= 0.0) & (cdf <= 1.0))
    assert np.isfinite(sample).all()
    assert sample.min() >= a and sample.max() <= b


def test_invalid_interval_raises_on_rvs():
    with pytest.raises(ValueError):
        trunc_exp.rvs(1.0, 1.0, 0.25, size=10)
