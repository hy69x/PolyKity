"""
diffusion.py — Water Diffusion with Arrhenius Temperature Dependence
=====================================================================
Solves Fick's 2nd Law with:
  • Porosity-dependent effective diffusivity (Bruggeman tortuosity)
  • Crystallinity reduction (crystalline regions block diffusion)
  • Arrhenius temperature scaling

    ∂C/∂t = ∂/∂x [ D_eff(x,T) · ∂C/∂x ]

Boundary conditions:
    C(0,t) = C_sat   |   C(L,t) = C_sat
"""

import numpy as np
from mesh.scaffold_geometry import (
    N, dx, Dw_0, phi_0, C_water_sat,
    temperature, T_ref, Ea_diff, R_gas,
)


# ============================================================================
# Effective diffusion coefficient
# ============================================================================

def diffusion_coefficient(
    porosity: np.ndarray,
    chi: np.ndarray,
    T: float | None = None,
) -> np.ndarray:
    """
    Compute effective water diffusivity at each node.

    Three factors modify the base diffusivity:

    1. **Porosity** — Bruggeman tortuosity:  (φ / φ_0)^1.5
    2. **Crystallinity** — crystalline regions are impermeable:  (1 - χ)
    3. **Temperature** — Arrhenius:  exp[-Ea / R · (1/T - 1/T_ref)]

    Parameters
    ----------
    porosity : ndarray – current porosity at each node
    chi      : ndarray – crystallinity fraction at each node
    T        : float   – temperature [K] (defaults to config value)

    Returns
    -------
    D_eff : ndarray – effective diffusion coefficient [m²/s]
    """
    T = T if T is not None else temperature

    # Base + porosity correction
    D = Dw_0 * (porosity / phi_0) ** 1.5

    # Crystallinity barrier (crystalline phase blocks diffusion)
    D *= (1.0 - chi)

    # Arrhenius temperature scaling
    if T != T_ref:
        arrhenius_factor = np.exp(-Ea_diff / R_gas * (1.0 / T - 1.0 / T_ref))
        D *= arrhenius_factor

    return D


# ============================================================================
# One time-step of water diffusion
# ============================================================================

def step_water_diffusion(
    C_w: np.ndarray,
    D_eff: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Advance water concentration by one explicit time step.

    Uses central differences with arithmetic-averaged D at cell faces.

    Parameters
    ----------
    C_w   : ndarray, shape (N,) – water concentration [mol/m³]
    D_eff : ndarray, shape (N,) – effective diffusivity [m²/s]
    dt    : float                – time step [s]

    Returns
    -------
    C_new : ndarray – updated water concentration
    """
    C_new = C_w.copy()

    for i in range(1, N - 1):
        D_right = 0.5 * (D_eff[i] + D_eff[i + 1])
        D_left  = 0.5 * (D_eff[i] + D_eff[i - 1])
        flux = (D_right * (C_w[i + 1] - C_w[i])
              - D_left  * (C_w[i] - C_w[i - 1])) / dx**2
        C_new[i] = C_w[i] + dt * flux

    # Dirichlet BCs
    C_new[0]  = C_water_sat
    C_new[-1] = C_water_sat

    np.clip(C_new, 0, C_water_sat, out=C_new)
    return C_new
