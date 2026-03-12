"""
scaffold_geometry.py — Scaffold Mesh, Material Parameters & Config Loader
==========================================================================
Central source of truth for the simulation.  All parameters are loaded
from ``config.yaml`` (or overridden programmatically for the dashboard).
Provides:

* Spatial grid (1-D finite-difference nodes)
* Time-stepping parameters
* PLA material constants
* Initial field allocation for **all** simulation variables
"""

import os
import numpy as np
import yaml


# ============================================================================
# CONFIG LOADER
# ============================================================================

_DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "..", "config.yaml")


def load_config(path: str | None = None) -> dict:
    """
    Load simulation parameters from a YAML config file.

    Parameters
    ----------
    path : str or None
        Path to the YAML file.  Defaults to ``<project>/config.yaml``.

    Returns
    -------
    cfg : dict – nested configuration dictionary.
    """
    path = path or _DEFAULT_CONFIG
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


# ============================================================================
# MODULE-LEVEL DEFAULTS  (loaded once at import time)
# ============================================================================

_cfg = load_config()

# ---- Geometry --------------------------------------------------------------
L       = _cfg["geometry"]["thickness_m"]
N       = _cfg["geometry"]["num_nodes"]
dx      = L / (N - 1)
x       = np.linspace(0, L, N)

# ---- Time -------------------------------------------------------------------
WEEKS   = _cfg["time"]["weeks"]
T_TOTAL = WEEKS * 7 * 24 * 3600
dt      = _cfg["time"]["dt_s"]
N_STEPS = int(T_TOTAL / dt)

# ---- Material ---------------------------------------------------------------
Dw_0      = _cfg["material"]["Dw_0"]
k_hyd     = _cfg["material"]["k_hyd"]
Mn_0      = _cfg["material"]["Mn_0"]
Mn_min    = _cfg["material"]["Mn_min"]
phi_0     = _cfg["material"]["phi_0"]
E_0       = _cfg["material"]["E_0"]
E_failure = _cfg["material"]["E_failure"]

# ---- Crystallinity ----------------------------------------------------------
chi_0     = _cfg["crystallinity"]["chi_0"]
chi_max   = _cfg["crystallinity"]["chi_max"]
k_cryst   = _cfg["crystallinity"]["k_cryst"]

# ---- Environment ------------------------------------------------------------
C_water_sat  = _cfg["environment"]["C_water_sat"]
pH_0         = _cfg["environment"]["pH_0"]
pH_min       = _cfg["environment"]["pH_min"]
temperature  = _cfg["environment"]["temperature_K"]
T_ref        = _cfg["environment"]["T_ref_K"]

# ---- Arrhenius --------------------------------------------------------------
Ea_diff  = _cfg["arrhenius"]["Ea_diffusion"]
Ea_hyd   = _cfg["arrhenius"]["Ea_hydrolysis"]
R_gas    = 8.314               # Universal gas constant [J/(mol·K)]

# ---- Oligomer transport -----------------------------------------------------
D_olig           = _cfg["oligomer"]["D_olig"]
Mn_soluble       = _cfg["oligomer"]["Mn_soluble"]
dissolution_rate = _cfg["oligomer"]["dissolution_rate"]

# ---- Drug release -----------------------------------------------------------
drug_enabled  = _cfg["drug"]["enabled"]
C_drug_0      = _cfg["drug"]["C_drug_0"]
D_drug        = _cfg["drug"]["D_drug"]
drug_release_rate = _cfg["drug"]["release_rate"]

# ---- Plotting ---------------------------------------------------------------
snapshot_weeks = _cfg["plotting"]["snapshot_weeks"]
save_dpi       = _cfg["plotting"]["save_dpi"]
dark_theme     = _cfg["plotting"]["dark_theme"]


# ============================================================================
# INITIAL FIELD ALLOCATION
# ============================================================================

def create_initial_fields() -> dict:
    """
    Allocate and return **all** initial state vectors.

    Returns
    -------
    fields : dict with keys
        C_w    – water concentration [mol/m³]
        Mn     – molecular weight [g/mol]
        phi    – porosity [-]
        E      – Young's modulus [MPa]
        pH     – local pH
        chi    – crystallinity fraction [-]
        C_olig – soluble oligomer concentration [mol/m³]
        C_drug – drug concentration [mg/L]
    """
    C_w = np.zeros(N)
    C_w[0]  = C_water_sat
    C_w[-1] = C_water_sat

    fields = {
        "C_w":    C_w,
        "Mn":     np.full(N, Mn_0),
        "phi":    np.full(N, phi_0),
        "E":      np.full(N, E_0),
        "pH":     np.full(N, pH_0),
        "chi":    np.full(N, chi_0),
        "C_olig": np.zeros(N),
        "C_drug": np.full(N, C_drug_0) if drug_enabled else np.zeros(N),
    }
    return fields
