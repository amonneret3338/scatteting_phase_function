"""Modèle analytique de Henyey-Greenstein."""

import numpy as np
from .angular import validate_mu


def compute_hg_phase(g, mu):
    """
    Fonction de phase de Henyey-Greenstein avec normalisation 4pi.

    Pour -1 < g < 1 :
        p(mu) = (1-g²) / (1 + g² - 2*g*mu)^(3/2)
    Elle vérifie intégrale[-1,1] p(mu) dmu = 2 et son facteur
    d'asymétrie théorique est g.
    """
    g = float(g)
    if not np.isfinite(g) or not (-1.0 < g < 1.0):
        raise ValueError("Le paramètre g de Henyey-Greenstein doit être dans ]-1, 1[.")
    mu_values = validate_mu(mu)
    denominator = 1.0 + g*g - 2.0*g*mu_values
    return (1.0 - g*g) / np.power(denominator, 1.5)
