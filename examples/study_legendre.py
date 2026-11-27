"""Projection de Mie et de Henyey-Greenstein (même g) sur les polynômes de Legendre."""

import numpy as np
import matplotlib.pyplot as plt
from phasefunc import load_optical_constants, compute_mie_phase, compute_hg_phase
from phasefunc.legendre import (
    mie_nmax, gauss_legendre_grid, legendre_coefficients, hg_legendre_coefficients,
    legendre_series, legendre_l2_error,
)
from phasefunc.plotting import plot_phase_functions

OPTICAL_FILE = "data/water_hale.txt"
WAVELENGTH_UM = 0.55
RADIUS_UM = 25.0
L_TRUNC = [8, 16,32, 64, 128, 256, 512]      # ordres de troncature à comparer
N_ANGLES = 18001                 # grille fine (theta uniforme) pour les tracés


def main():
    optics = load_optical_constants(OPTICAL_FILE)
    x = 2.0 * np.pi * RADIUS_UM / WAVELENGTH_UM
    l_max = 2 * mie_nmax(x)                    # au-delà, chi_l(Mie) = 0 exactement
    mu_q, w_q = gauss_legendre_grid(l_max + 20)  # quadrature exacte pour Mie

    # --- coefficients : Mie (quadrature), HG (analytique + vérification numérique)
    mie_q = compute_mie_phase(wavelength_um=WAVELENGTH_UM, mu=mu_q,
                              optical_constants=optics, x=x)
    g = mie_q.g_mie
    chi_mie = legendre_coefficients(mu_q, w_q, mie_q.p, l_max)
    chi_hg = hg_legendre_coefficients(g, l_max)
    chi_hg_num = legendre_coefficients(mu_q, w_q, compute_hg_phase(g, mu_q), l_max)

    print(f"x = {x:.2f}, l_max = 2*nmax = {l_max}, g (Mie) = {g:.6f}")
    print(f"chi_0 (Mie) = {chi_mie[0]:.10f}   chi_1/3 (Mie) = {chi_mie[1]/3:.8f}")
    print(f"max |chi_HG numérique - analytique| = {np.max(np.abs(chi_hg_num - chi_hg)):.2e}")

    # --- grille fine et fonctions exactes
    mu = np.cos(np.deg2rad(np.linspace(0.0, 180.0, N_ANGLES)))
    p_mie = compute_mie_phase(wavelength_um=WAVELENGTH_UM, mu=mu,
                              optical_constants=optics, x=x).p
    p_hg = compute_hg_phase(g, mu)

    # --- erreur L2 (Parseval) et tableau de troncatures
    err_mie, err_hg = legendre_l2_error(chi_mie), legendre_l2_error(chi_hg)
    print(f"\n{'L':>5} {'err L2 Mie':>11} {'err L2 HG':>10} "
          f"{'min p_L Mie':>12} {'p_L(0)/p(0) Mie':>16}")
    curves = {"Mie exact": p_mie}
    for L in [L for L in L_TRUNC if L <= l_max]:
        p_L = legendre_series(chi_mie, mu, L)
        curves[f"Mie, L={L}"] = p_L
        print(f"{L:5d} {err_mie[L]:11.3e} {err_hg[L]:10.3e} "
              f"{p_L.min():12.3e} {p_L[0]/p_mie[0]:16.4f}")

    # --- figure 1 : spectre des coefficients et erreur de troncature
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    l = np.arange(l_max + 1)
    ax1.loglog(l, np.maximum(np.abs(chi_mie) / (2*l + 1), 1e-16), label="Mie")
    ax1.loglog(l, np.abs(chi_hg) / (2*l + 1), label=f"HG (g={g:.4f}) : $g^l$")
    ax1.set(xlabel="l", ylabel=r"$|\chi_l|/(2l+1)$", title="Spectre de Legendre")
    ax2.loglog(l, np.maximum(err_mie, 1e-16), label="Mie")
    ax2.loglog(l, np.maximum(err_hg, 1e-16), label="HG")
    ax2.set(xlabel="L (ordre de troncature)", ylabel=r"$\|p-p_L\|_2/\|p\|_2$",
            title="Erreur L2 de troncature")
    for ax in (ax1, ax2):
        ax.grid(True, which="both", alpha=0.3); ax.legend()
    fig.tight_layout()

    # --- figure 2 : reconstructions tronquées (valeurs <= 0 non tracées en log)
    plot_phase_functions(mu, curves, title=f"Mie tronquée, r={RADIUS_UM:g} µm, "
                         f"λ={WAVELENGTH_UM:g} µm")
    plt.show()


if __name__ == "__main__":
    main()
