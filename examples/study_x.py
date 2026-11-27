"""Influence du rayon (et donc de x) à longueur d'onde fixe."""

import numpy as np
import matplotlib.pyplot as plt
from phasefunc import load_optical_constants, compute_mie_phase
from phasefunc.metrics import phase_metrics
from phasefunc.plotting import plot_phase_functions

OPTICAL_FILE = "data/water_hale.txt"
WAVELENGTH_UM = 0.55
RADII_UM = [25.0, 100.0, 1000.0]
N_ANGLES = 18001

def main():
    optics = load_optical_constants(OPTICAL_FILE)
    theta = np.linspace(0.0, 180.0, N_ANGLES)
    mu = np.cos(np.deg2rad(theta))
    curves = {}

    print(f"{'r [µm]':>12} {'x':>14} {'g Mie':>12} {'g intégré':>12} {'norme':>12}")
    for radius in RADII_UM:
        result = compute_mie_phase(
            wavelength_um=WAVELENGTH_UM, mu=mu,
            optical_constants=optics, radius_um=radius,
        )
        metrics = phase_metrics(mu, result.p)
        curves[f"r={radius:g} µm (x={result.x:.3g})"] = result.p
        print(f"{radius:12.4g} {result.x:14.5g} {result.g_mie:12.6f} "
              f"{metrics.g:12.6f} {metrics.normalization:12.6f}")

    plot_phase_functions(
        mu, curves, title=f"Influence du rayon, λ={WAVELENGTH_UM:g} µm"
    )
    plt.show()

if __name__ == "__main__":
    main()
