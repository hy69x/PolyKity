"""
drug_release.py — Degradation-Triggered Drug Release
=====================================================
Many bone tissue scaffolds are loaded with bioactive agents (BMP-2,
antibiotics, dexamethasone).  Drug release is governed by:

  1. **Diffusion** — the drug diffuses outward through the porous matrix.
  2. **Degradation trigger** — as porosity increases the drug gains more
     pathways to escape, accelerating release.

    ∂C_drug/∂t = D_drug_eff · ∂²C_drug/∂x²  −  k_rel · Δφ · C_drug

Boundary conditions:
    C_drug(0,t) = 0   (drug washes away at surface)
    C_drug(L,t) = 0
"""

import numpy as np
from mesh.scaffold_geometry import (
    N, dx, D_drug, drug_release_rate, phi_0,
)


# ============================================================================
# Drug diffusion + release step
# ============================================================================

def step_drug_release(
    C_drug: np.ndarray,
    phi: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Advance drug concentration by one time step.

    Parameters
    ----------
    C_drug : ndarray – current drug concentration [mg/L]
    phi    : ndarray – current porosity [-]
    dt     : float   – time step [s]

    Returns
    -------
    C_new : ndarray – updated drug concentration
    """
    # Effective drug diffusivity increases with porosity
    D_eff = D_drug * (phi / phi_0) ** 1.5

    C_new = C_drug.copy()
    for i in range(1, N - 1):
        D_r = 0.5 * (D_eff[i] + D_eff[i + 1])
        D_l = 0.5 * (D_eff[i] + D_eff[i - 1])
        laplacian = (D_r * (C_drug[i + 1] - C_drug[i])
                   - D_l * (C_drug[i] - C_drug[i - 1])) / dx**2

        # Degradation-triggered release: more porosity → faster release
        porosity_drive = (phi[i] - phi_0) / (1.0 - phi_0 + 1e-12)
        release = drug_release_rate * porosity_drive * C_drug[i]

        C_new[i] = C_drug[i] + dt * (laplacian - release)

    # Dirichlet BCs — drug removed at surfaces by body fluid
    C_new[0]  = 0.0
    C_new[-1] = 0.0

    np.clip(C_new, 0, None, out=C_new)
    return C_new


# ============================================================================
# Drug release metrics
# ============================================================================

def cumulative_release_pct(
    C_drug: np.ndarray,
    C_drug_0: float,
) -> float:
    """
    Percentage of total drug that has been released from the scaffold.

    Parameters
    ----------
    C_drug   : ndarray – current drug concentration profile
    C_drug_0 : float   – initial uniform drug concentration

    Returns
    -------
    release_pct : float – cumulative drug release [%]
    """
    if C_drug_0 <= 0:
        return 0.0
    remaining = np.mean(C_drug) / C_drug_0
    return (1.0 - remaining) * 100
