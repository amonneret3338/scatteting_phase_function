"""Influence de la longueur d'onde à rayon physique fixe."""

import numpy as np
import matplotlib.pyplot as plt
from phasefunc import load_optical_constants, compute_mie_phase
from phasefunc.metrics import phase_metrics
from phasefunc.plotting import plot_phase_functions

#OPTICAL_FILE = "data/water_hale.txt"
OPTICAL_FILE = "data/water_Max_Chapados.txt"
RADIUS_UM = 25 
#WAVELENGTHS_UM = [0.2, 2.0, 20.0, 200]
WAVELENGTHS_UM = [5000, 7500, 10000]
N_ANGLES = 18001

def main():
    optics = load_optical_constants(OPTICAL_FILE)
    theta = np.linspace(0.0, 180.0, N_ANGLES)
    mu = np.cos(np.deg2rad(theta))
    curves = {}

    print(f"{'lambda [µm]':>14} {'x':>14} {'g Mie':>12} {'g intégré':>12}")
    for wavelength in WAVELENGTHS_UM:
        result = compute_mie_phase(
            wavelength_um=wavelength, mu=mu,
            optical_constants=optics, radius_um=RADIUS_UM,
        )
        metrics = phase_metrics(mu, result.p)
        curves[f"λ={wavelength:g} µm (x={result.x:.3g})"] = result.p
        print(f"{wavelength:14.5g} {result.x:14.5g} "
              f"{result.g_mie:12.6f} {metrics.g:12.6f}")

    plot_phase_functions(
        mu, curves, title=f"Influence de λ, r={RADIUS_UM:g} µm"
    )
    plt.show()

if __name__ == "__main__":
    main()
