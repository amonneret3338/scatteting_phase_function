import numpy as np
import pytest

from phasefunc import OpticalConstants, compute_mie_phase, compute_hg_phase
from phasefunc.legendre import (
    gauss_legendre_grid, legendre_coefficients, hg_legendre_coefficients,
    legendre_series, legendre_l2_error, mie_nmax,
)


def test_gauss_legendre_weights():
    mu, w = gauss_legendre_grid(1000)
    assert w.sum() == pytest.approx(2.0, abs=1e-12)


@pytest.mark.parametrize("g", [0.0, 0.5, 0.8])
def test_hg_numeric_matches_analytic(g):
    mu, w = gauss_legendre_grid(400)
    chi = legendre_coefficients(mu, w, compute_hg_phase(g, mu), 60)
    assert np.allclose(chi, hg_legendre_coefficients(g, 60), atol=1e-10)
    assert chi[0] == pytest.approx(1.0) and chi[1] == pytest.approx(3 * g, abs=1e-10)


def test_polynomial_roundtrip():
    rng = np.random.default_rng(0)
    chi_ref = rng.normal(size=12)
    mu, w = gauss_legendre_grid(50)
    chi = legendre_coefficients(mu, w, legendre_series(chi_ref, mu), 11)
    assert np.allclose(chi, chi_ref, atol=1e-12)


def test_l2_error_decreases_to_zero():
    err = legendre_l2_error(hg_legendre_coefficients(0.7, 80))
    assert np.all(np.diff(err) <= 1e-12) and err[-1] == 0.0


def test_mie_is_exact_polynomial():
    """chi_0 = 1, chi_1 = 3 g_Mie, chi_l = 0 pour l > 2 nmax."""
    optics = OpticalConstants([0.3, 1.0], [1.33, 1.33], [1e-9, 1e-9])
    x = 20.0
    l_max = 2 * mie_nmax(x)
    mu, w = gauss_legendre_grid(l_max + 20)
    res = compute_mie_phase(wavelength_um=0.55, mu=mu, optical_constants=optics, x=x)
    chi = legendre_coefficients(mu, w, res.p, l_max + 15)
    assert chi[0] == pytest.approx(1.0, abs=1e-10)
    assert chi[1] == pytest.approx(3 * res.g_mie, abs=1e-8)
    assert np.max(np.abs(chi[l_max + 1:])) < 1e-8
