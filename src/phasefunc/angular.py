"""Outils de validation et de construction des grilles angulaires."""

import numpy as np


def validate_mu(mu):
    """Valide et retourne mu comme tableau NumPy 1D de flottants."""
    values = np.asarray(mu, dtype=float)
    if values.ndim != 1:
        raise ValueError("mu doit être un tableau unidimensionnel.")
    if values.size < 2:
        raise ValueError("La grille mu doit contenir au moins deux points.")
    if not np.all(np.isfinite(values)):
        raise ValueError("mu contient des valeurs non finies.")
    tol = 1e-12
    if np.any(values < -1.0 - tol) or np.any(values > 1.0 + tol):
        raise ValueError("Toutes les valeurs de mu doivent appartenir à [-1, 1].")
    if np.unique(values).size != values.size:
        raise ValueError("La grille mu ne doit pas contenir de doublons.")
    return np.clip(values, -1.0, 1.0)


def make_mu_grid(n_mu=18001, spacing="uniform_mu"):
    """
    Construit une grille mu.

    spacing='uniform_mu' : pas constant en mu.
    spacing='uniform_theta' : pas constant en theta entre 0 et pi,
                              utile pour reproduire le script initial.
    """
    if not isinstance(n_mu, int) or n_mu < 2:
        raise ValueError("n_mu doit être un entier supérieur ou égal à 2.")
    if spacing == "uniform_mu":
        return np.linspace(-1.0, 1.0, n_mu)
    if spacing == "uniform_theta":
        theta = np.linspace(0.0, np.pi, n_mu)
        return np.cos(theta)
    raise ValueError("spacing doit être 'uniform_mu' ou 'uniform_theta'.")


def mu_to_theta_deg(mu):
    """Convertit mu en angle theta en degrés."""
    values = validate_mu(mu)
    return np.rad2deg(np.arccos(values))
