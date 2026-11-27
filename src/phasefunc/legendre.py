"""Projection d'une fonction de phase sur les polynômes de Legendre.

Convention (norm. 4pi, cf. README) :
    p(mu) = sum_l chi_l P_l(mu),   chi_l = (2l+1)/2 * int_{-1}^{1} p P_l dmu
donc chi_0 = 1 et chi_1 = 3g. Pour Henyey-Greenstein : chi_l = (2l+1) g^l.

Pour Mie, p(mu) est EXACTEMENT un polynôme de degré 2*nmax (S1 et S2 sont des
polynômes de degré nmax en mu) : chi_l = 0 pour l > 2*nmax, et une quadrature
de Gauss-Legendre à n_quad >= 2*nmax points donne tous les chi_l exacts.
"""

import numpy as np
from numpy.polynomial import legendre as _leg

from .angular import validate_mu


def mie_nmax(x):
    """Nombre de termes de la série de Mie (critère de Wiscombe, utilisé par miepython)."""
    return int(x + 4.0 * x ** (1.0 / 3.0) + 2.0)


def gauss_legendre_grid(n_quad):
    """Noeuds mu et poids de Gauss-Legendre sur [-1, 1] (mu croissant)."""
    return _leg.leggauss(int(n_quad))


def legendre_coefficients(mu, weights, p, l_max):
    """
    chi_l pour l = 0..l_max, par quadrature : chi_l = (2l+1)/2 * sum_i w_i p_i P_l(mu_i).
    mu et weights doivent être une quadrature (typiquement gauss_legendre_grid) ;
    p est la fonction de phase évaluée aux noeuds mu.
    """
    mu = validate_mu(mu)
    weights = np.asarray(weights, dtype=float)
    p = np.asarray(p, dtype=float)
    if not (mu.shape == weights.shape == p.shape):
        raise ValueError("mu, weights et p doivent avoir la même taille.")
    if not 0 <= l_max < mu.size:
        raise ValueError("Il faut 0 <= l_max < nombre de noeuds de quadrature.")
    vander = _leg.legvander(mu, l_max)          # vander[i, l] = P_l(mu_i)
    l = np.arange(l_max + 1)
    return 0.5 * (2 * l + 1) * (vander.T @ (weights * p))


def hg_legendre_coefficients(g, l_max):
    """Coefficients analytiques de Henyey-Greenstein : chi_l = (2l+1) g^l."""
    l = np.arange(l_max + 1)
    return (2 * l + 1) * float(g) ** l


def legendre_series(chi, mu, l_trunc=None):
    """Série tronquée sum_{l<=l_trunc} chi_l P_l(mu), évaluée en mu quelconque."""
    chi = np.asarray(chi, dtype=float)
    if l_trunc is not None:
        chi = chi[: int(l_trunc) + 1]
    return _leg.legval(validate_mu(mu), chi)


def legendre_l2_error(chi):
    """
    Erreur L2 relative ||p - p_L|| / ||p|| pour L = 0..len(chi)-1 (Parseval) :
    ||p||^2 = sum_l 2 chi_l^2 / (2l+1). Pas besoin de reconstruire p.
    """
    chi = np.asarray(chi, dtype=float)
    l = np.arange(chi.size)
    energy = 2.0 * chi**2 / (2 * l + 1)
    tail = np.cumsum(energy[::-1])[::-1] - energy      # somme sur l > L
    return np.sqrt(np.maximum(tail, 0.0) / energy.sum())
