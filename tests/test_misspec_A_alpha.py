"""Misspec A halves only the causal anticipated-affect -> CAE coefficient."""
import numpy as np

from misspec import CAE_AA_IDX, CAE_SC_IDX, CAUSAL_ALPHA_SCALE, scale_cae_alphas
from vani_env import THETA_CAE_NAMES


def test_only_alpha_AA_is_scaled():
    theta = np.arange(1.0, len(THETA_CAE_NAMES) + 1.0)
    out = scale_cae_alphas(theta, CAUSAL_ALPHA_SCALE)
    expected = theta.copy()
    expected[CAE_AA_IDX] *= CAUSAL_ALPHA_SCALE
    np.testing.assert_allclose(out, expected)
    assert out[CAE_SC_IDX] == theta[CAE_SC_IDX]
    assert out is not theta and theta[CAE_AA_IDX] == CAE_AA_IDX + 1.0


def test_scale_one_is_identity():
    theta = np.ones(len(THETA_CAE_NAMES))
    assert scale_cae_alphas(theta, 1.0) is theta
