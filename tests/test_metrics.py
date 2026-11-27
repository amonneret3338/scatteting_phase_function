import numpy as np
import pytest

from phasefunc.henyey_greenstein import compute_hg_phase
from phasefunc.metrics import phase_metrics, check_phase_function
from phasefunc.angular import validate_mu, make_mu_grid


@pytest.mark.parametrize("g", [-0.8, -0.2, 0.0, 0.5, 0.9])
def test_hg_normalization_and_asymmetry(g):
    mu = np.linspace(-1.0, 1.0, 200001)
    p = compute_hg_phase(g, mu)
    metrics = phase_metrics(mu, p)
    assert metrics.normalization == pytest.approx(2.0, rel=1e-6)
    assert metrics.g == pytest.approx(g, abs=2e-6)


def test_hg_isotropic_case():
    mu = np.linspace(-1.0, 1.0, 101)
    p = compute_hg_phase(0.0, mu)
    assert np.allclose(p, 1.0)
    check_phase_function(mu, p)


def test_validation_rejects_bad_mu():
    with pytest.raises(ValueError):
        validate_mu([0.0, 1.1])
    with pytest.raises(ValueError):
        validate_mu([0.0, 0.0])


def test_uniform_theta_grid():
    mu = make_mu_grid(101, "uniform_theta")
    assert mu[0] == pytest.approx(1.0)
    assert mu[-1] == pytest.approx(-1.0)
