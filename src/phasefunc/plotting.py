"""Fonctions de représentation communes."""

import numpy as np
import matplotlib.pyplot as plt

from .angular import validate_mu, mu_to_theta_deg


def plot_phase_functions(mu, curves, *, title, log_y=True,
                         theta_min_deg=0.0, theta_max_deg=180.0):
    """
    Trace plusieurs fonctions de phase.
    curves : dictionnaire {label: tableau p(mu)}.
    """
    mu_values = validate_mu(mu)
    theta = mu_to_theta_deg(mu_values)
    order = np.argsort(theta)
    fig, ax = plt.subplots(figsize=(8, 5))

    for label, p in curves.items():
        p = np.asarray(p, dtype=float)
        if p.shape != mu_values.shape:
            raise ValueError(f"La courbe '{label}' n'a pas la même taille que mu.")
        if log_y:
            positive = p > 0
            ax.semilogy(theta[order][positive[order]], p[order][positive[order]],
                        label=label)
        else:
            ax.plot(theta[order], p[order], label=label)

    ax.set_xlabel(r"Angle de diffusion $\theta$ [°]")
    ax.set_ylabel(r"Fonction de phase $p(\mu)$ [normalisation $4\pi$]")
    ax.set_title(title)
    ax.set_xlim(theta_min_deg, theta_max_deg)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig, ax
