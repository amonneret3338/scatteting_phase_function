"""Modèle de diffusion de Mie basé sur miepython."""

from dataclasses import dataclass
import numpy as np

from .angular import validate_mu
from .optics import OpticalConstants


@dataclass(frozen=True)
class MiePhaseResult:
    p: np.ndarray
    x: float
    wavelength_um: float
    radius_um: float
    refractive_index: complex
    qsca: float
    g_mie: float


def compute_mie_phase(*, wavelength_um, mu, optical_constants,
                      radius_um=None, x=None):
    """
    Calcule p(mu) avec miepython, convention norm='4pi'.

    Fournir exactement l'un des paramètres radius_um ou x.
    Si radius_um est donné, x=2*pi*radius_um/wavelength_um.
    """
    mu_values = validate_mu(mu)
    if not isinstance(optical_constants, OpticalConstants):
        raise TypeError("optical_constants doit être un objet OpticalConstants.")
    if (radius_um is None) == (x is None):
        raise ValueError("Fournir exactement l'un des deux paramètres : radius_um ou x.")

    wavelength_um = float(wavelength_um)
    if not np.isfinite(wavelength_um) or wavelength_um <= 0:
        raise ValueError("wavelength_um doit être strictement positif et fini.")

    if radius_um is not None:
        radius_um = float(radius_um)
        if not np.isfinite(radius_um) or radius_um <= 0:
            raise ValueError("radius_um doit être strictement positif et fini.")
        x_value = 2.0 * np.pi * radius_um / wavelength_um
    else:
        x_value = float(x)
        if not np.isfinite(x_value) or x_value <= 0:
            raise ValueError("x doit être strictement positif et fini.")
        radius_um = x_value * wavelength_um / (2.0 * np.pi)

    m = optical_constants.at(wavelength_um)

    # Import différé : les modèles analytiques restent utilisables sans Miepython.
    try:
        import miepython as mie
    except ImportError as exc:
        raise ImportError("Le modèle de Mie nécessite miepython. Installe le projet avec `python -m pip install -e .`.") from exc

    # La grille mu est transmise telle quelle : l'ordre des points est conservé.
    p = np.asarray(mie.i_unpolarized(m, x_value, mu_values, norm="4pi"), dtype=float)
    _, qsca, _, g_mie = mie.efficiencies_mx(m, x_value)

    return MiePhaseResult(
        p=p,
        x=x_value,
        wavelength_um=wavelength_um,
        radius_um=radius_um,
        refractive_index=m,
        qsca=float(qsca),
        g_mie=float(g_mie),
    )
