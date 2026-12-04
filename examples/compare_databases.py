"""Comparaison de deux bases de constantes optiques (n, k) et de leur effet sur Mie."""

import numpy as np
import matplotlib.pyplot as plt
from phasefunc import load_optical_constants, compare_optical_constants, common_wavelength_range
from phasefunc.compare import compare_mie_efficiencies

FILE_A = "data/water_hale.txt"
FILE_B = "data/water_Max_Chapados.txt"     # deuxième base : à placer dans data/
WL_MIN, WL_MAX = None, None         # None = tout l'intervalle commun ; sinon dans [lo, hi]
RADIUS_UM = 1000.0                     # rayon pour la propagation vers Mie


def main():
    a, b = load_optical_constants(FILE_A), load_optical_constants(FILE_B)
    lo, hi = common_wavelength_range(a, b)
    print(f"A : {a.source} [{a.wavelength_um[0]:g}, {a.wavelength_um[-1]:g}] µm")
    print(f"B : {b.source} [{b.wavelength_um[0]:g}, {b.wavelength_um[-1]:g}] µm")
    print(f"Intervalle commun : [{lo:g}, {hi:g}] µm")

    comp = compare_optical_constants(a, b, wl_min=WL_MIN, wl_max=WL_MAX)
    wl = comp.wavelength_um
    print(f"Grille : {wl.size} points dans [{wl[0]:g}, {wl[-1]:g}] µm")
    for name, s in comp.summary().items():
        print(f"{name}: max|Δ|={s['max_abs']:.3e} (à {s['wl_max_abs_um']:g} µm), "
              f"rms={s['rms_abs']:.3e}, max relatif={s['max_rel']:.3e}")

    ea, eb = compare_mie_efficiencies(comp, RADIUS_UM)
    print(f"Mie (r={RADIUS_UM:g} µm) : max|ΔQsca|={np.max(np.abs(ea['qsca']-eb['qsca'])):.3e}, "
          f"max|Δg|={np.max(np.abs(ea['g']-eb['g'])):.3e}")

    la, lb = "A", "B"
    fig, ax = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    ax[0, 0].plot(wl, comp.n_a, label=la); ax[0, 0].plot(wl, comp.n_b, "--", label=lb)
    ax[0, 0].set_ylabel("n")
    ax[0, 1].loglog(wl, np.maximum(comp.k_a, 1e-16), label=la)
    ax[0, 1].loglog(wl, np.maximum(comp.k_b, 1e-16), "--", label=lb)
    ax[0, 1].set_ylabel("k")
    ax[0, 2].plot(wl, comp.dn); ax[0, 2].set_ylabel("Δn = n_A − n_B")
    ax[1, 0].plot(wl, ea["qsca"], label=la); ax[1, 0].plot(wl, eb["qsca"], "--", label=lb)
    ax[1, 0].set_ylabel("Q_sca")
    ax[1, 1].loglog(wl, np.maximum(1 - ea["omega"], 1e-16), label=la)
    ax[1, 1].loglog(wl, np.maximum(1 - eb["omega"], 1e-16), "--", label=lb)
    ax[1, 1].set_ylabel("1 − ω")
    ax[1, 2].plot(wl, ea["g"], label=la); ax[1, 2].plot(wl, eb["g"], "--", label=lb)
    ax[1, 2].set_ylabel("g")
    for i, axe in enumerate(ax.ravel()):
        axe.grid(True, which="both", alpha=0.3)
        if i not in (2, 5):
            axe.legend()
        if i >= 3:
            axe.set_xlabel("λ [µm]")
    fig.suptitle(f"A = {a.source}  |  B = {b.source}  |  r = {RADIUS_UM:g} µm")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
