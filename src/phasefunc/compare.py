"""Comparaison de deux bases de constantes optiques sur leur intervalle spectral commun.

Règle : aucune extrapolation. La comparaison ne porte que sur l'intersection des
plages tabulées des deux bases (éventuellement restreinte par l'utilisateur) ;
toute demande hors de cet intervalle lève une ValueError.
"""

from dataclasses import dataclass
import numpy as np

from .optics import OpticalConstants


def common_wavelength_range(a, b):
    """Intersection [lo, hi] (µm) des plages tabulées de a et b ; erreur si vide."""
    lo = max(a.wavelength_um[0], b.wavelength_um[0])
    hi = min(a.wavelength_um[-1], b.wavelength_um[-1])
    if not lo < hi:
        raise ValueError(
            "Aucun intervalle spectral commun : "
            f"{a.source} couvre [{a.wavelength_um[0]:g}, {a.wavelength_um[-1]:g}] µm, "
            f"{b.source} couvre [{b.wavelength_um[0]:g}, {b.wavelength_um[-1]:g}] µm."
        )
    return float(lo), float(hi)


def _stats(x, y, wl):
    d = x - y
    ref = 0.5 * (np.abs(x) + np.abs(y))
    rel = np.divide(np.abs(d), ref, out=np.zeros_like(d), where=ref > 0)
    i = int(np.argmax(np.abs(d)))
    return {
        "max_abs": float(np.abs(d).max()),
        "rms_abs": float(np.sqrt(np.mean(d**2))),     # sur les points de la grille
        "max_rel": float(rel.max()),                  # relatif à la moyenne |a|,|b|
        "wl_max_abs_um": float(wl[i]),
    }


@dataclass(frozen=True)
class OpticalComparison:
    """n et k des deux bases (a, b), interpolés sur la même grille wavelength_um."""
    wavelength_um: np.ndarray
    n_a: np.ndarray
    k_a: np.ndarray
    n_b: np.ndarray
    k_b: np.ndarray
    source_a: str
    source_b: str

    @property
    def dn(self):
        return self.n_a - self.n_b      # écart a - b

    @property
    def dk(self):
        return self.k_a - self.k_b

    def summary(self):
        """Statistiques d'écart {"n": {...}, "k": {...}} (max/rms absolus, max relatif, lambda du max)."""
        wl = self.wavelength_um
        return {"n": _stats(self.n_a, self.n_b, wl), "k": _stats(self.k_a, self.k_b, wl)}


def compare_optical_constants(a, b, *, wl_min=None, wl_max=None, wavelengths_um=None):
    """
    Interpole a et b (OpticalConstants) sur une grille commune, dans l'intervalle
    spectral commun aux deux bases.

    Par défaut, la grille est l'union des points tabulés des deux bases dans
    l'intervalle (elle conserve la résolution des bandes d'absorption). On peut :
      - restreindre l'intervalle avec wl_min / wl_max (doit rester dans l'intersection) ;
      - OU imposer sa propre grille avec wavelengths_um (doit être dans l'intersection).
    """
    for obj in (a, b):
        if not isinstance(obj, OpticalConstants):
            raise TypeError("a et b doivent être des objets OpticalConstants.")
    lo, hi = common_wavelength_range(a, b)

    if wavelengths_um is None:
        lo_r = lo if wl_min is None else float(wl_min)
        hi_r = hi if wl_max is None else float(wl_max)
        if not (lo <= lo_r < hi_r <= hi):
            raise ValueError(
                f"Intervalle demandé [{lo_r:g}, {hi_r:g}] µm invalide ou hors de "
                f"l'intervalle commun [{lo:g}, {hi:g}] µm."
            )
        wl = np.union1d(a.wavelength_um, b.wavelength_um)
        wl = np.union1d(wl[(wl >= lo_r) & (wl <= hi_r)], [lo_r, hi_r])
    else:
        if wl_min is not None or wl_max is not None:
            raise ValueError("wl_min/wl_max et wavelengths_um sont exclusifs.")
        wl = np.unique(np.asarray(wavelengths_um, dtype=float))
        if wl.size == 0 or not np.all(np.isfinite(wl)):
            raise ValueError("wavelengths_um doit contenir des valeurs finies.")
        if wl[0] < lo or wl[-1] > hi:
            raise ValueError(
                f"wavelengths_um [{wl[0]:g}, {wl[-1]:g}] µm déborde de "
                f"l'intervalle commun [{lo:g}, {hi:g}] µm."
            )

    return OpticalComparison(
        wavelength_um=wl,
        n_a=np.interp(wl, a.wavelength_um, a.n), k_a=np.interp(wl, a.wavelength_um, a.k),
        n_b=np.interp(wl, b.wavelength_um, b.n), k_b=np.interp(wl, b.wavelength_um, b.k),
        source_a=a.source, source_b=b.source,
    )


def compare_mie_efficiencies(comparison, radius_um):
    """
    Propage la différence entre bases jusqu'à Mie, pour des gouttes de rayon radius_um.

    Retourne (eff_a, eff_b), chacun un dict de tableaux sur comparison.wavelength_um :
    "qext", "qsca", "omega" (= qsca/qext) et "g".
    """
    radius_um = float(radius_um)
    if not np.isfinite(radius_um) or radius_um <= 0:
        raise ValueError("radius_um doit être strictement positif et fini.")
    try:
        import miepython as mie
    except ImportError as exc:
        raise ImportError("Nécessite miepython (`python -m pip install -e .`).") from exc

    wl = comparison.wavelength_um
    out = []
    for n, k in ((comparison.n_a, comparison.k_a), (comparison.n_b, comparison.k_b)):
        qext, qsca, _, g = mie.efficiencies(n - 1j * k, 2.0 * radius_um, wl)
        qext, qsca, g = (np.asarray(v, dtype=float) for v in (qext, qsca, g))
        out.append({"qext": qext, "qsca": qsca, "omega": qsca / qext, "g": g})
    return tuple(out)
