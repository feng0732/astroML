import numpy as np
from numpy.testing import assert_allclose

import matplotlib
matplotlib.use('Agg')  # don't display plots
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from astroML.plotting.tools import draw_ellipse


def _rotated_covariance(sigma1, sigma2, alpha):
    R = np.array([[np.cos(alpha), -np.sin(alpha)],
                  [np.sin(alpha), np.cos(alpha)]])
    return R @ np.diag([sigma1 ** 2, sigma2 ** 2]) @ R.T


def test_draw_ellipse_elongated():
    # a strongly elongated covariance rotated away from the coordinate
    # axes.  The old trace-minus-discriminant formula loses the minor axis
    # through cancellation; the determinant-based eigendecomposition keeps
    # it.  The ratio is kept within what the covariance entries themselves
    # can represent in float64 -- once the small eigenvalue falls below the
    # rounding floor of the entries no matrix method can recover it.
    sigma1, sigma2, alpha = 1.0, 1e-4, 0.7
    C = _rotated_covariance(sigma1, sigma2, alpha)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    draw_ellipse([0.0, 0.0], C, scales=[1], ax=ax)
    ellipse = ax.patches[0]
    plt.close(fig)

    assert isinstance(ellipse, Ellipse)
    assert_allclose(ellipse.width / 2.0, sigma1, rtol=1e-12)
    assert_allclose(ellipse.height / 2.0, sigma2, rtol=1e-7)
    assert_allclose(np.sin(2 * np.radians(ellipse.angle)),
                    np.sin(2 * alpha), atol=1e-12)


def test_draw_ellipse_collinear():
    # rank-one covariance: degenerate ellipse, never NaN
    v = np.array([np.cos(0.3), np.sin(0.3)])
    C = np.outer(v, v)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    draw_ellipse([1.0, -1.0], C, scales=[1, 2], ax=ax)
    for patch in ax.patches:
        assert np.isfinite(patch.width) and np.isfinite(patch.height)
        assert patch.height == 0.0
        assert_allclose(patch.width / 2.0, 1.0, rtol=1e-12)
    plt.close(fig)
