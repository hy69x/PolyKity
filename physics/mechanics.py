"""
mechanics.py — Mechanical Property Degradation & Failure Detection
===================================================================
Computes spatially varying Young's modulus and detects structural
failure when the scaffold can no longer bear physiological load.

Two mechanisms reduce stiffness:
  1. Chain-length weakening  — (Mn / Mn₀)^0.5
  2. Porosity weakening      — (1 − φ)² (Gibson-Ashby foam scaling)

Also provides mass-loss calculation from porosity + Mn fields.
"""

import numpy as np
from mesh.scaffold_geometry import Mn_0, E_0, phi_0, E_failure


# ============================================================================
# Young's modulus
# ============================================================================

def update_youngs_modulus(
    Mn: np.ndarray,
    phi: np.ndarray,
) -> np.ndarray:
    """
    Young's modulus at each spatial node.

        E = E₀ · (Mn/Mn₀)^0.5 · (1−φ)²

    Returns
    -------
    E : ndarray – Young's modulus [MPa], clamped to [0, E₀]
    """
    E = E_0 * (Mn / Mn_0)**0.5 * (1 - phi)**2
    np.clip(E, 0, E_0, out=E)
    return E


# ============================================================================
# Failure detection
# ============================================================================

def check_failure(E: np.ndarray) -> bool:
    """
    Return True if the average Young's modulus has dropped below the
    failure threshold defined in config.

    Parameters
    ----------
    E : ndarray – Young's modulus profile [MPa]

    Returns
    -------
    failed : bool
    """
    return float(np.mean(E)) < E_failure


# ============================================================================
# Mass loss
# ============================================================================

def compute_mass_loss(
    Mn: np.ndarray,
    phi: np.ndarray,
) -> float:
    """
    Percentage mass loss averaged over the scaffold.

        mass_fraction = mean[(1−φ) · (Mn/Mn₀)] / (1−φ₀)

    Returns
    -------
    mass_loss_pct : float – cumulative mass loss [%]
    """
    solid_initial = 1 - phi_0
    solid_current = (1 - phi) * (Mn / Mn_0)
    pct = (1 - np.mean(solid_current) / solid_initial) * 100
    return max(pct, 0.0)
