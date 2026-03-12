"""
oligomer_transport.py — Soluble Oligomer Diffusion & Mass Transport
====================================================================
When polymer chains are shortened by hydrolysis below a critical Mn,
they become water-soluble oligomers.  These oligomers:

  1. Generate at a rate proportional to (Mn_soluble − Mn_local)
     wherever Mn has dropped below the solubility threshold.
  2. Diffuse outward through the porous scaffold.
  3. Leave the scaffold at the surfaces (Dirichlet BC = 0 at faces).

The oligomer flux leaving the surfaces drives the **true mass loss**.
"""

import numpy as np
from mesh.scaffold_geometry import (
    N, dx, D_olig, Mn_soluble, Mn_0, dissolution_rate, C_water_sat,
)


# ============================================================================
# Oligomer source term
# ============================================================================

def oligomer_source(
    Mn: np.ndarray,
    C_w: np.ndarray,
) -> np.ndarray:
    """
    Rate of soluble oligomer production at each node.

    Oligomers form only where Mn < Mn_soluble:

        S = k_diss · (1 − Mn / Mn_soluble) · (C_w / C_sat)

    The water factor ensures dry regions cannot dissolve polymer.

    Parameters
    ----------
    Mn  : ndarray – molecular weight [g/mol]
    C_w : ndarray – water concentration [mol/m³]

    Returns
    -------
    S : ndarray – oligomer source [mol/m³/s]
    """
    mask = Mn < Mn_soluble
    S = np.zeros(N)
    S[mask] = (dissolution_rate
               * (1.0 - Mn[mask] / Mn_soluble)
               * (C_w[mask] / C_water_sat))
    return S


# ============================================================================
# Oligomer diffusion step
# ============================================================================

def step_oligomer_diffusion(
    C_olig: np.ndarray,
    source: np.ndarray,
    phi: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Advance oligomer concentration by one time step.

    Explicit finite differences for diffusion + source term:

        ∂C_olig/∂t = D_olig · φ^1.5 · ∂²C_olig/∂x² + S

    Boundary conditions:
        C_olig(0,t) = 0   (oligomers wash away at surfaces)
        C_olig(L,t) = 0

    Parameters
    ----------
    C_olig : ndarray – current oligomer concentration [mol/m³]
    source : ndarray – oligomer production rate [mol/m³/s]
    phi    : ndarray – porosity (affects effective diffusivity)
    dt     : float   – time step [s]

    Returns
    -------
    C_new : ndarray – updated oligomer concentration
    """
    # Effective oligomer diffusivity (increases with porosity)
    D_eff = D_olig * phi**1.5

    C_new = C_olig.copy()
    for i in range(1, N - 1):
        D_r = 0.5 * (D_eff[i] + D_eff[i + 1])
        D_l = 0.5 * (D_eff[i] + D_eff[i - 1])
        laplacian = (D_r * (C_olig[i + 1] - C_olig[i])
                   - D_l * (C_olig[i] - C_olig[i - 1])) / dx**2
        C_new[i] = C_olig[i] + dt * (laplacian + source[i])

    # Dirichlet BCs — oligomers wash out at surfaces
    C_new[0]  = 0.0
    C_new[-1] = 0.0

    np.clip(C_new, 0, None, out=C_new)
    return C_new
