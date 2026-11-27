"""Grandeurs intégrales et contrôles des fonctions de phase."""

from dataclasses import dataclass
import numpy as np

from .angular import validate_mu


@dataclass(frozen=True)
class PhaseMetrics:
    normalization: float
    g: float
    minimum: float
    maximum: float


def _sorted_arrays(mu, p):
    mu = validate_mu(mu)
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or p.shape != mu.shape:
        raise ValueError("p et mu doivent être des tableaux 1D de même taille.")
    if not np.all(np.isfinite(p)):
        raise ValueError("La fonction de phase contient des valeurs non finies.")
    order = np.argsort(mu)
    return mu[order], p[order]


def phase_metrics(mu, p):
    """
    Calcule N = intégrale p dmu et g = intégrale(mu*p)dmu / N.
    Pour la convention 4pi, N doit être égal à 2.
    """
    mu_sorted, p_sorted = _sorted_arrays(mu, p)
    normalization = float(np.trapezoid(p_sorted, mu_sorted)
                          if hasattr(np, "trapezoid")
                          else np.trapz(p_sorted, mu_sorted))
    if not np.isfinite(normalization) or abs(normalization) < 1e-15:
        raise ValueError("Normalisation nulle ou non finie : impossible de calculer g.")
    numerator = float(np.trapezoid(mu_sorted * p_sorted, mu_sorted)
                      if hasattr(np, "trapezoid")
                      else np.trapz(mu_sorted * p_sorted, mu_sorted))
    return PhaseMetrics(
        normalization=normalization,
        g=numerator / normalization,
        minimum=float(np.min(p_sorted)),
        maximum=float(np.max(p_sorted)),
    )


def check_phase_function(mu, p, *, expected_normalization=2.0,
                         normalization_rtol=1e-3, normalization_atol=1e-6,
                         positivity_tol=1e-12):
    """Lève ValueError si les contrôles de base échouent."""
    metrics = phase_metrics(mu, p)
    if metrics.minimum < -positivity_tol:
        raise ValueError(f"Fonction de phase négative : minimum={metrics.minimum:g}.")
    if not np.isclose(metrics.normalization, expected_normalization,
                      rtol=normalization_rtol, atol=normalization_atol):
        raise ValueError(
            f"Normalisation incorrecte : {metrics.normalization:.8g}, "
            f"attendu {expected_normalization:.8g}. "
            "Vérifier notamment le raffinement et la couverture angulaire."
        )
    return metrics
