"""Outils de calcul et d'étude des fonctions de phase de diffusion."""

from .mie import MiePhaseResult, compute_mie_phase
from .optics import OpticalConstants, load_optical_constants
from .henyey_greenstein import compute_hg_phase
from .compare import (
    OpticalComparison, compare_optical_constants, common_wavelength_range,
    compare_mie_efficiencies,
)
from .legendre import legendre_coefficients, hg_legendre_coefficients, legendre_series

__all__ = [
    "MiePhaseResult",
    "compute_mie_phase",
    "OpticalConstants",
    "load_optical_constants",
    "compute_hg_phase",
    "OpticalComparison",
    "compare_optical_constants",
    "common_wavelength_range",
    "compare_mie_efficiencies",
    "legendre_coefficients",
    "hg_legendre_coefficients",
    "legendre_series",
]
