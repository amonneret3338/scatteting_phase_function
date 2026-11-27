"""Chargement et interpolation des constantes optiques."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class OpticalConstants:
    wavelength_um: np.ndarray
    n: np.ndarray
    k: np.ndarray
    source: str = "<memory>"

    def __post_init__(self):
        wl = np.asarray(self.wavelength_um, dtype=float)
        n = np.asarray(self.n, dtype=float)
        k = np.asarray(self.k, dtype=float)
        if wl.ndim != 1 or n.ndim != 1 or k.ndim != 1:
            raise ValueError("Les colonnes optiques doivent être unidimensionnelles.")
        if not (wl.size == n.size == k.size) or wl.size < 2:
            raise ValueError("Les colonnes lambda, n et k doivent avoir la même taille (>=2).")
        if not (np.all(np.isfinite(wl)) and np.all(np.isfinite(n)) and np.all(np.isfinite(k))):
            raise ValueError("Les constantes optiques contiennent des valeurs non finies.")
        if np.any(wl <= 0):
            raise ValueError("Les longueurs d'onde doivent être strictement positives.")
        order = np.argsort(wl)
        wl, n, k = wl[order], n[order], k[order]
        if np.any(np.diff(wl) <= 0):
            raise ValueError("Les longueurs d'onde du fichier doivent être uniques.")
        object.__setattr__(self, "wavelength_um", wl)
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "k", k)

    def at(self, wavelength_um, *, allow_extrapolation=False):
        """Retourne m=n-i*k interpolé à wavelength_um."""
        wavelength_um = float(wavelength_um)
        if not np.isfinite(wavelength_um) or wavelength_um <= 0:
            raise ValueError("La longueur d'onde doit être positive et finie.")
        lo, hi = self.wavelength_um[0], self.wavelength_um[-1]
        if not allow_extrapolation and not (lo <= wavelength_um <= hi):
            raise ValueError(
                f"lambda={wavelength_um:g} µm hors de la plage [{lo:g}, {hi:g}] µm."
            )
        n_value = float(np.interp(wavelength_um, self.wavelength_um, self.n))
        k_value = float(np.interp(wavelength_um, self.wavelength_um, self.k))
        return n_value - 1j * k_value


def load_optical_constants(filename):
    """Lit un fichier texte à trois colonnes : lambda [µm], n, k."""
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier de constantes optiques introuvable : {path}")
    try:
        data = np.loadtxt(path, comments="#", ndmin=2)
    except ValueError as exc:
        raise ValueError(f"Impossible de lire les trois colonnes de {path}.") from exc
    if data.shape[1] < 3:
        raise ValueError(f"{path} doit contenir au moins trois colonnes : lambda, n, k.")
    return OpticalConstants(data[:, 0], data[:, 1], data[:, 2], str(path))
