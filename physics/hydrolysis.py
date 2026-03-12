"""
hydrolysis.py — Hydrolysis, pH Tracking, Crystallinity & Molecular Weight
==========================================================================
Models four tightly coupled phenomena:

1. **Hydrolysis rate** — ester bond cleavage, accelerated by water, low pH,
   and autocatalysis (low Mn → more acidic end-groups).  Includes
   Arrhenius temperature dependence.

2. **pH evolution** — lactic acid production from hydrolysis lowers the
   local pH, which feeds back into the hydrolysis rate.

3. **Crystallinity evolution** — amorphous regions degrade first, so
   crystallinity *increases* over time — this slows further degradation
   (self-limiting behaviour observed experimentally in PLA).

4. **Molecular weight decay & porosity increase** — chain scission
   reduces Mn; short soluble chains dissolve, increasing porosity.
"""

import numpy as np
from mesh.scaffold_geometry import (
    Mn_0, Mn_min, phi_0, k_hyd, pH_0, pH_min,
    chi_max, k_cryst,
    temperature, T_ref, Ea_hyd, R_gas,
)


# ============================================================================
# Arrhenius factor for hydrolysis
# ============================================================================

def _arrhenius_hyd(T: float) -> float:
    """Arrhenius multiplier relative to the reference temperature."""
    if T == T_ref:
        return 1.0
    return np.exp(-Ea_hyd / R_gas * (1.0 / T - 1.0 / T_ref))


# ============================================================================
# Hydrolysis rate
# ============================================================================

def hydrolysis_rate(
    C_w: np.ndarray,
    Mn: np.ndarray,
    pH: np.ndarray,
    chi: np.ndarray,
    T: float | None = None,
) -> np.ndarray:
    """
    Volumetric hydrolysis rate at each node.

        R = k_hyd · C_w[mol/L] · (Mn₀/Mn)        ← autocatalysis
                   · 10^(pH₀ - pH)                 ← acid acceleration
                   · (1 - χ)                        ← only amorphous phase reacts
                   · arrhenius(T)

    Parameters
    ----------
    C_w : ndarray – water concentration [mol/m³]
    Mn  : ndarray – molecular weight [g/mol]
    pH  : ndarray – local pH
    chi : ndarray – crystallinity [-]
    T   : float   – temperature [K]

    Returns
    -------
    R : ndarray – hydrolysis rate [mol/m³/s]
    """
    T = T if T is not None else temperature
    C_w_molL = C_w / 1000.0

    R = (k_hyd
         * C_w_molL
         * (Mn_0 / Mn)                     # autocatalytic
         * np.power(10.0, np.clip(pH_0 - pH, 0, 4))  # acid catalysis (capped)
         * (1.0 - chi)                      # amorphous fraction only
         * _arrhenius_hyd(T))

    return R


# ============================================================================
# Molecular weight evolution
# ============================================================================

def step_molecular_weight(
    Mn: np.ndarray,
    R_hyd: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Update Mn from chain scission.

        dMn/dt = −k_deg · Mn · R_hyd

    Parameters
    ----------
    Mn    : ndarray – current Mn [g/mol]
    R_hyd : ndarray – hydrolysis rate [mol/m³/s]
    dt    : float   – time step [s]

    Returns
    -------
    Mn_new : ndarray – clamped to [Mn_min, Mn_0]
    """
    k_deg = 1e-6
    Mn_new = Mn - k_deg * Mn * R_hyd * dt
    np.clip(Mn_new, Mn_min, Mn_0, out=Mn_new)
    return Mn_new


# ============================================================================
# pH evolution
# ============================================================================

def update_pH(
    pH: np.ndarray,
    R_hyd: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Compute local pH change from lactic acid production.

    Each hydrolysis event produces one carboxylic acid end-group.
    The pH drop is proportional to the accumulated acid concentration.

        dpH/dt = −k_pH · R_hyd

    Parameters
    ----------
    pH    : ndarray – current pH
    R_hyd : ndarray – hydrolysis rate [mol/m³/s]
    dt    : float   – time step [s]

    Returns
    -------
    pH_new : ndarray – clamped to [pH_min, pH_0]
    """
    k_pH = 5e-7                # pH drop rate per unit hydrolysis rate
    pH_new = pH - k_pH * R_hyd * dt
    np.clip(pH_new, pH_min, pH_0, out=pH_new)
    return pH_new


# ============================================================================
# Crystallinity evolution
# ============================================================================

def update_crystallinity(
    chi: np.ndarray,
    Mn: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Update crystallinity fraction.

    As amorphous regions are preferentially degraded, the remaining
    material becomes more crystalline (chemi-crystallisation).

        dχ/dt = k_cryst · (χ_max - χ) · (1 - Mn/Mn₀)

    The driving force is (1 − Mn/Mn₀): more degradation → faster
    crystallisation.  Saturates at χ_max.

    Parameters
    ----------
    chi : ndarray – current crystallinity [-]
    Mn  : ndarray – molecular weight [g/mol]
    dt  : float   – time step [s]

    Returns
    -------
    chi_new : ndarray – updated crystallinity [-]
    """
    degradation_drive = 1.0 - Mn / Mn_0
    chi_new = chi + k_cryst * (chi_max - chi) * degradation_drive * dt
    np.clip(chi_new, 0, chi_max, out=chi_new)
    return chi_new


# ============================================================================
# Porosity evolution
# ============================================================================

def update_porosity(Mn: np.ndarray) -> np.ndarray:
    """
    Porosity from molecular weight (quadratic relationship).

        φ = φ₀ + (1 − φ₀) · [1 − (Mn/Mn₀)²]
    """
    ratio = Mn / Mn_0
    phi = phi_0 + (1 - phi_0) * (1 - ratio**2)
    np.clip(phi, phi_0, 1.0, out=phi)
    return phi
