"""Étude de convergence de la fonction de phase selon la grille angulaire."""

import numpy as np
import matplotlib.pyplot as plt
from phasefunc import load_optical_constants, compute_mie_phase
from phasefunc.angular import make_mu_grid
from phasefunc.metrics import phase_metrics
from phasefunc.plotting import plot_phase_functions

OPTICAL_FILE = "data/water_hale.txt"
WAVELENGTH_UM = 0.55
RADIUS_UM = 100.0
N_ANGLES_LIST = [181, 721, 1801, 7201, 18001]

def main():
    optics = load_optical_constants(OPTICAL_FILE)
    curves = {}

    print(f"{'N angles':>12} {'g intégré':>14} {'norme':>14} {'p(mu=1)':>14}")
    for n_angles in N_ANGLES_LIST:
        # Grille uniforme en theta, comme dans le script d'origine.
        mu = make_mu_grid(n_angles, spacing="uniform_theta")
        result = compute_mie_phase(
            wavelength_um=WAVELENGTH_UM, mu=mu,
            optical_constants=optics, radius_um=RADIUS_UM,
        )
        metrics = phase_metrics(mu, result.p)
        curves[f"N={n_angles}"] = result.p
        forward_index = int(np.argmax(mu))
        print(f"{n_angles:12d} {metrics.g:14.8f} "
              f"{metrics.normalization:14.8f} {result.p[forward_index]:14.6g}")

    # Les courbes ont des grilles différentes : on ne les superpose pas
    # dans une seule figure via la fonction commune. On trace ici chaque
    # grille sur ses propres abscisses.
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, p in curves.items():
        n = int(label.split("=")[1])
        mu = make_mu_grid(n, spacing="uniform_theta")
        theta = np.rad2deg(np.arccos(mu))
        order = np.argsort(theta)
        positive = p > 0
        ax.semilogy(theta[order][positive[order]], p[order][positive[order]],
                    label=label)
    ax.set_xlabel(r"Angle de diffusion $\theta$ [°]")
    ax.set_ylabel(r"$p(\mu)$ [normalisation $4\pi$]")
    ax.set_title(f"Convergence angulaire, r={RADIUS_UM:g} µm, λ={WAVELENGTH_UM:g} µm")
    ax.set_xlim(0, 180)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
