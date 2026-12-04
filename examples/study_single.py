"""Calcul d'une fonction de phase pour un seul rayon et une longueur d'onde."""

import numpy as np
from phasefunc import load_optical_constants, compute_mie_phase
from phasefunc.metrics import phase_metrics, check_phase_function
from phasefunc.plotting import plot_phase_functions

OPTICAL_FILE = "data/water_hale.txt"
WAVELENGTH_UM = 0.4
RADIUS_UM = 1000
N_ANGLES = 180001

def main():
    optics = load_optical_constants(OPTICAL_FILE)
    theta = np.linspace(0.0, 180.0, N_ANGLES)
    mu = np.cos(np.deg2rad(theta))

    result = compute_mie_phase(
        wavelength_um=WAVELENGTH_UM, mu=mu,
        optical_constants=optics, radius_um=RADIUS_UM,
    )
    metrics = phase_metrics(mu, result.p)
    check_phase_function(mu, result.p, normalization_rtol=5e-2)

    print(f"lambda = {result.wavelength_um:g} µm")
    print(f"r = {result.radius_um:g} µm ; x = {result.x:.6g}")
    print(f"m = {result.refractive_index}")
    print(f"Qsca = {result.qsca:.6g}")
    print(f"g (miepython) = {result.g_mie:.8f}")
    print(f"g (intégré) = {metrics.g:.8f}")
    print(f"intégrale p dmu = {metrics.normalization:.8f}")

    plot_phase_functions(
        mu, {f"Mie, r={RADIUS_UM:g} µm": result.p},
        title=f"Fonction de phase de Mie, λ={WAVELENGTH_UM:g} µm",
    )
    import matplotlib.pyplot as plt
    plt.show()

if __name__ == "__main__":
    main()
