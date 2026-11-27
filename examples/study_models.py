"""Comparaison de Mie et Henyey-Greenstein."""

import numpy as np
import matplotlib.pyplot as plt
from phasefunc import (
    load_optical_constants, compute_mie_phase, compute_hg_phase
)
from phasefunc.metrics import phase_metrics
from phasefunc.plotting import plot_phase_functions

OPTICAL_FILE = "data/water_hale.txt"
WAVELENGTH_UM = 0.55
RADIUS_UM = 25.0
N_ANGLES = 18001

def main():
    optics = load_optical_constants(OPTICAL_FILE)
    theta = np.linspace(0.0, 180.0, N_ANGLES)
    mu = np.cos(np.deg2rad(theta))

    mie_result = compute_mie_phase(
        wavelength_um=WAVELENGTH_UM, mu=mu,
        optical_constants=optics, radius_um=RADIUS_UM,
    )

    # HG utilise ici le g de Mie : comparaison à facteur d'asymétrie identique.
    p_hg = compute_hg_phase(mie_result.g_mie, mu)

    print(f"g Mie = {mie_result.g_mie:.8f}")
    print(f"g intégré Mie = {phase_metrics(mu, mie_result.p).g:.8f}")
    print(f"g intégré HG = {phase_metrics(mu, p_hg).g:.8f}")

    plot_phase_functions(
        mu,
        {"Mie": mie_result.p, f"Henyey-Greenstein (g={mie_result.g_mie:.4f})": p_hg},
        title=f"Comparaison des modèles, r={RADIUS_UM:g} µm, λ={WAVELENGTH_UM:g} µm",
    )
    plt.show()

if __name__ == "__main__":
    main()
