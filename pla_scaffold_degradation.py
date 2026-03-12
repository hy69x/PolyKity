"""
PLA Scaffold Degradation Simulation for Bone Tissue Engineering
================================================================
A 1-D finite-difference simulation coupling five physics modules:
  1. Water diffusion (Fick's 2nd Law)
  2. Hydrolysis kinetics (ester bond cleavage)
  3. Molecular weight evolution
  4. Porosity evolution
  5. Mechanical degradation (Young's modulus)

Dependencies: NumPy, SciPy, Matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm

# ============================================================================
# PHYSICAL CONSTANTS & PLA MATERIAL PARAMETERS
# ============================================================================

# Scaffold geometry
L = 2e-3                  # Scaffold thickness [m]
N = 50                    # Number of spatial nodes
dx = L / (N - 1)          # Spatial step [m]
x = np.linspace(0, L, N)  # Spatial grid [m]

# Time parameters
WEEKS = 24                # Total simulation time [weeks]
T_TOTAL = WEEKS * 7 * 24 * 3600  # Total time [s]
dt = 50.0                 # Time step [s] (small enough for stability)
N_STEPS = int(T_TOTAL / dt)

# PLA material properties
Dw_0 = 1e-12              # Initial water diffusion coefficient [m²/s]
k_hyd = 1e-4              # Hydrolysis rate constant [L/(mol·s)]
Mn_0 = 100_000.0          # Initial number-average molecular weight [g/mol]
phi_0 = 0.30              # Initial porosity [-]
E_0 = 3500.0              # Initial Young's modulus [MPa]

# Water properties
C_water_sat = 55_500.0    # Saturation water concentration [mol/m³] (~55.5 mol/L)

# Derived constants for the model
Mn_crit = 5_000.0         # Critical Mn below which scaffold fully degrades [g/mol]
rho_PLA = 1.24e6          # PLA density [g/m³] (1.24 g/cm³)


# ============================================================================
# MODULE 1: WATER DIFFUSION — Fick's 2nd Law
# ============================================================================

def diffusion_coefficient(porosity):
    """
    Effective water diffusion coefficient as a function of porosity.
    As the scaffold becomes more porous, water penetrates more easily.
    Uses a Bruggeman-type tortuosity correction.

    D_eff = D_w0 * (porosity / phi_0)^1.5
    """
    return Dw_0 * (porosity / phi_0) ** 1.5


def step_water_diffusion(C_w, D_eff, dt, dx):
    """
    Advance water concentration by one time step using explicit finite
    differences for Fick's 2nd Law:

        ∂C/∂t = ∂/∂x [D_eff(x) · ∂C/∂x]

    Boundary conditions:
        C(0, t) = C_sat   (left surface exposed to body fluid)
        C(L, t) = C_sat   (right surface exposed to body fluid)

    Parameters
    ----------
    C_w   : ndarray – current water concentration profile [mol/m³]
    D_eff : ndarray – spatially varying diffusion coefficient [m²/s]
    dt    : float   – time step [s]
    dx    : float   – spatial step [m]

    Returns
    -------
    C_new : ndarray – updated water concentration profile
    """
    C_new = C_w.copy()

    # Interior nodes — central difference with spatially varying D
    for i in range(1, N - 1):
        D_right = 0.5 * (D_eff[i] + D_eff[i + 1])
        D_left  = 0.5 * (D_eff[i] + D_eff[i - 1])
        flux = (D_right * (C_w[i + 1] - C_w[i]) -
                D_left  * (C_w[i] - C_w[i - 1])) / dx**2
        C_new[i] = C_w[i] + dt * flux

    # Dirichlet BCs: surfaces in contact with body fluid
    C_new[0]  = C_water_sat
    C_new[-1] = C_water_sat

    # Clamp to physical range
    np.clip(C_new, 0, C_water_sat, out=C_new)
    return C_new


# ============================================================================
# MODULE 2: HYDROLYSIS KINETICS — Ester Bond Cleavage
# ============================================================================

def hydrolysis_rate(C_w, Mn):
    """
    Compute the local rate of ester bond scission.
    The rate depends on local water concentration and the remaining
    ester bond density (inversely proportional to Mn).

        R_hyd = k_hyd · C_w · (Mn_0 / Mn)

    Higher water concentration and lower molecular weight accelerate
    autocatalytic degradation (acidic oligomers catalyse further hydrolysis).

    Parameters
    ----------
    C_w : ndarray – water concentration [mol/m³]
    Mn  : ndarray – molecular weight [g/mol]

    Returns
    -------
    R   : ndarray – hydrolysis rate [mol/m³/s]
    """
    # Convert C_w from mol/m³ to mol/L for rate law consistency
    C_w_molL = C_w / 1000.0
    R = k_hyd * C_w_molL * (Mn_0 / Mn)
    return R


# ============================================================================
# MODULE 3: MOLECULAR WEIGHT EVOLUTION
# ============================================================================

def step_molecular_weight(Mn, R_hyd, dt):
    """
    Update number-average molecular weight from chain scission events.

        dMn/dt = -k_deg · Mn · R_hyd

    where k_deg is a scaling factor derived so that molecular weight
    drops on a physically realistic timescale for PLA (~6–12 months
    for significant degradation).

    Parameters
    ----------
    Mn    : ndarray – current molecular weight [g/mol]
    R_hyd : ndarray – hydrolysis rate [mol/m³/s]
    dt    : float   – time step [s]

    Returns
    -------
    Mn_new : ndarray – updated molecular weight
    """
    # Degradation scaling factor [m³/mol]
    k_deg = 1e-6
    Mn_new = Mn - k_deg * Mn * R_hyd * dt

    # Enforce minimum molecular weight (monomer ~72 g/mol for lactic acid)
    np.clip(Mn_new, 72.0, Mn_0, out=Mn_new)
    return Mn_new


# ============================================================================
# MODULE 4: POROSITY EVOLUTION
# ============================================================================

def update_porosity(phi, Mn):
    """
    Porosity increases as polymer chains break down and dissolve.
    The relationship follows a sigmoidal curve with respect to
    molecular weight loss:

        φ = φ_0 + (1 - φ_0) · [1 - (Mn / Mn_0)^2]

    When Mn = Mn_0 → φ = φ_0 (initial porosity)
    When Mn → 0    → φ → 1   (fully porous / dissolved)

    Parameters
    ----------
    phi : ndarray – current porosity (unused, recomputed from Mn)
    Mn  : ndarray – current molecular weight [g/mol]

    Returns
    -------
    phi_new : ndarray – updated porosity
    """
    ratio = Mn / Mn_0
    phi_new = phi_0 + (1 - phi_0) * (1 - ratio**2)
    np.clip(phi_new, phi_0, 1.0, out=phi_new)
    return phi_new


# ============================================================================
# MODULE 5: MECHANICAL DEGRADATION — Young's Modulus
# ============================================================================

def update_youngs_modulus(Mn, phi):
    """
    Young's modulus depends on both molecular weight and porosity.
    Uses a combined power-law / exponential model:

        E = E_0 · (Mn / Mn_0)^0.5 · (1 - φ)^2

    The first factor captures chain-length-dependent stiffness.
    The second factor accounts for load-bearing area reduction
    from increasing porosity (Gibson-Ashby foam scaling).

    Parameters
    ----------
    Mn  : ndarray – molecular weight [g/mol]
    phi : ndarray – porosity [-]

    Returns
    -------
    E : ndarray – Young's modulus [MPa]
    """
    E = E_0 * (Mn / Mn_0)**0.5 * (1 - phi)**2
    np.clip(E, 0, E_0, out=E)
    return E


# ============================================================================
# MASS LOSS CALCULATION
# ============================================================================

def compute_mass_loss(Mn, phi):
    """
    Compute the percentage mass loss integrated over the scaffold.
    Mass loss is related to the amount of polymer that has been
    dissolved (converted to soluble oligomers).

        mass_remaining_fraction = mean[(1 - φ) · (Mn / Mn_0)]

    This accounts for both volumetric loss (porosity) and
    chain scission (lower Mn chains dissolve faster).

    Parameters
    ----------
    Mn  : ndarray – molecular weight profile
    phi : ndarray – porosity profile

    Returns
    -------
    mass_loss_pct : float – percentage mass loss [%]
    """
    # Initial solid fraction
    solid_initial = 1 - phi_0

    # Current solid fraction weighted by polymer integrity
    solid_current = (1 - phi) * (Mn / Mn_0)

    mass_loss_pct = (1 - np.mean(solid_current) / solid_initial) * 100
    return max(mass_loss_pct, 0.0)


# ============================================================================
# MAIN SIMULATION LOOP
# ============================================================================

def run_simulation():
    """
    Execute the coupled multi-physics simulation.

    Returns
    -------
    results : dict – time histories and spatial profiles for all fields
    """
    print("=" * 65)
    print("  PLA Scaffold Degradation Simulation")
    print("  Scaffold: 2 mm thick | 50 nodes | 24 weeks")
    print("=" * 65)

    # ---- Initialise field arrays ----
    C_w  = np.zeros(N)             # Water concentration [mol/m³]
    C_w[0]  = C_water_sat          # Left BC
    C_w[-1] = C_water_sat          # Right BC
    Mn   = np.full(N, Mn_0)        # Molecular weight [g/mol]
    phi  = np.full(N, phi_0)       # Porosity [-]
    E    = np.full(N, E_0)         # Young's modulus [MPa]

    # ---- Storage for post-processing ----
    save_interval = max(1, N_STEPS // 500)  # ~500 snapshots
    times_saved = []

    Cw_history  = []
    Mn_history  = []
    phi_history = []
    E_history   = []
    mass_loss_history = []

    week_snapshots_Cw = {}  # Water profiles at specific weeks
    snapshot_weeks = [0, 4, 8, 12, 24]

    # Save initial state
    times_saved.append(0.0)
    Cw_history.append(C_w.copy())
    Mn_history.append(Mn.copy())
    phi_history.append(phi.copy())
    E_history.append(E.copy())
    mass_loss_history.append(0.0)
    week_snapshots_Cw[0] = C_w.copy()

    print(f"\nRunning {N_STEPS:,} time steps (dt = {dt} s) ...")
    print(f"{'Week':>6s}  {'Avg Mn':>10s}  {'Avg φ':>8s}  "
          f"{'Avg E [MPa]':>12s}  {'Mass Loss %':>12s}")
    print("-" * 55)

    last_printed_week = -1

    for step in range(1, N_STEPS + 1):
        t = step * dt

        # 1) Compute effective diffusion coefficient
        D_eff = diffusion_coefficient(phi)

        # 2) Water diffusion
        C_w = step_water_diffusion(C_w, D_eff, dt, dx)

        # 3) Hydrolysis rate
        R_hyd = hydrolysis_rate(C_w, Mn)

        # 4) Molecular weight evolution
        Mn = step_molecular_weight(Mn, R_hyd, dt)

        # 5) Porosity evolution
        phi = update_porosity(phi, Mn)

        # 6) Mechanical property update
        E = update_youngs_modulus(Mn, phi)

        # ---- Save snapshots ----
        if step % save_interval == 0 or step == N_STEPS:
            times_saved.append(t)
            Cw_history.append(C_w.copy())
            Mn_history.append(Mn.copy())
            phi_history.append(phi.copy())
            E_history.append(E.copy())
            mass_loss_history.append(compute_mass_loss(Mn, phi))

        # ---- Check for week snapshots of water concentration ----
        current_week = t / (7 * 24 * 3600)
        for w in snapshot_weeks:
            if w not in week_snapshots_Cw:
                if current_week >= w:
                    week_snapshots_Cw[w] = C_w.copy()

        # ---- Console progress ----
        week_int = int(current_week)
        if week_int > last_printed_week and week_int % 4 == 0:
            last_printed_week = week_int
            ml = compute_mass_loss(Mn, phi)
            print(f"{week_int:>6d}  {np.mean(Mn):>10.0f}  {np.mean(phi):>8.4f}  "
                  f"{np.mean(E):>12.1f}  {ml:>12.2f}")

    print("-" * 55)
    print("Simulation complete.\n")

    # Convert to arrays
    times_saved = np.array(times_saved)
    times_weeks = times_saved / (7 * 24 * 3600)

    results = {
        "x": x,
        "times_weeks": times_weeks,
        "Cw_history": np.array(Cw_history),
        "Mn_history": np.array(Mn_history),
        "phi_history": np.array(phi_history),
        "E_history": np.array(E_history),
        "mass_loss": np.array(mass_loss_history),
        "week_snapshots_Cw": week_snapshots_Cw,
    }
    return results


# ============================================================================
# VISUALISATION — Five Publication-Quality Plots
# ============================================================================

def plot_results(results):
    """
    Generate the five requested plots with a polished, dark-themed style.
    """
    x_mm = results["x"] * 1e3  # Convert to mm
    tw   = results["times_weeks"]

    # ---- Global plot style ----
    plt.rcParams.update({
        "figure.facecolor": "#1a1a2e",
        "axes.facecolor":   "#16213e",
        "axes.edgecolor":   "#e0e0e0",
        "axes.labelcolor":  "#e0e0e0",
        "text.color":       "#e0e0e0",
        "xtick.color":      "#bbbbbb",
        "ytick.color":      "#bbbbbb",
        "grid.color":       "#2a2a4a",
        "grid.alpha":       0.5,
        "font.family":      "sans-serif",
        "font.size":        11,
    })

    colors = ["#00f5d4", "#00bbf9", "#9b5de5", "#f15bb5", "#fee440"]

    # =====================================================================
    # PLOT 1: Water Concentration Profiles at Selected Weeks
    # =====================================================================
    fig1, ax1 = plt.subplots(figsize=(9, 5.5))
    weeks = [0, 4, 8, 12, 24]
    for i, w in enumerate(weeks):
        profile = results["week_snapshots_Cw"][w]
        label = f"Week {w}"
        ax1.plot(x_mm, profile / 1000.0, linewidth=2.2,
                 color=colors[i], label=label, marker='o',
                 markersize=3, markevery=5)
    ax1.set_xlabel("Position along scaffold [mm]", fontsize=12)
    ax1.set_ylabel("Water concentration [mol/L]", fontsize=12)
    ax1.set_title("Water Diffusion Profiles Through PLA Scaffold",
                   fontsize=14, fontweight="bold", pad=15)
    ax1.legend(fontsize=10, loc="lower center", ncol=5,
               framealpha=0.3, edgecolor="#555")
    ax1.grid(True, linestyle="--", alpha=0.4)
    fig1.tight_layout()
    fig1.savefig("plot1_water_concentration.png", dpi=200, bbox_inches="tight")
    print("  ✓ Saved plot1_water_concentration.png")

    # =====================================================================
    # PLOT 2: Porosity Heatmap Over Time and Space
    # =====================================================================
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    phi_data = results["phi_history"].T  # shape: (N, n_times)
    extent = [tw[0], tw[-1], x_mm[0], x_mm[-1]]
    im = ax2.imshow(phi_data, aspect="auto", origin="lower", extent=extent,
                     cmap="magma", vmin=0.3, vmax=1.0,
                     interpolation="bilinear")
    cbar = fig2.colorbar(im, ax=ax2, label="Porosity [-]", pad=0.02)
    cbar.ax.yaxis.label.set_color("#e0e0e0")
    cbar.ax.tick_params(colors="#bbbbbb")
    ax2.set_xlabel("Time [weeks]", fontsize=12)
    ax2.set_ylabel("Position [mm]", fontsize=12)
    ax2.set_title("Porosity Evolution: Space × Time",
                   fontsize=14, fontweight="bold", pad=15)
    fig2.tight_layout()
    fig2.savefig("plot2_porosity_heatmap.png", dpi=200, bbox_inches="tight")
    print("  ✓ Saved plot2_porosity_heatmap.png")

    # =====================================================================
    # PLOT 3: Mass Loss % vs Time
    # =====================================================================
    fig3, ax3 = plt.subplots(figsize=(9, 5.5))
    ax3.fill_between(tw, results["mass_loss"], alpha=0.25, color="#f15bb5")
    ax3.plot(tw, results["mass_loss"], linewidth=2.5, color="#f15bb5",
             label="Mass loss", marker='o', markersize=2.5, markevery=20)
    ax3.set_xlabel("Time [weeks]", fontsize=12)
    ax3.set_ylabel("Mass loss [%]", fontsize=12)
    ax3.set_title("Cumulative Mass Loss During Degradation",
                   fontsize=14, fontweight="bold", pad=15)
    ax3.legend(fontsize=10, framealpha=0.3, edgecolor="#555")
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.set_xlim(0, 24)
    fig3.tight_layout()
    fig3.savefig("plot3_mass_loss.png", dpi=200, bbox_inches="tight")
    print("  ✓ Saved plot3_mass_loss.png")

    # =====================================================================
    # PLOT 4: Average Young's Modulus vs Time
    # =====================================================================
    fig4, ax4 = plt.subplots(figsize=(9, 5.5))
    E_avg = np.mean(results["E_history"], axis=1)
    ax4.fill_between(tw, E_avg, alpha=0.2, color="#00bbf9")
    ax4.plot(tw, E_avg, linewidth=2.5, color="#00bbf9",
             label="Avg. Young's modulus")

    # Also show min/max envelope
    E_min = np.min(results["E_history"], axis=1)
    E_max = np.max(results["E_history"], axis=1)
    ax4.fill_between(tw, E_min, E_max, alpha=0.1, color="#00bbf9")
    ax4.plot(tw, E_min, linewidth=1, color="#00bbf9", alpha=0.4, linestyle="--")
    ax4.plot(tw, E_max, linewidth=1, color="#00bbf9", alpha=0.4, linestyle="--")

    ax4.set_xlabel("Time [weeks]", fontsize=12)
    ax4.set_ylabel("Young's modulus [MPa]", fontsize=12)
    ax4.set_title("Mechanical Stiffness Degradation Over Time",
                   fontsize=14, fontweight="bold", pad=15)
    ax4.legend(fontsize=10, framealpha=0.3, edgecolor="#555",
               labels=["Average E", "Min–Max envelope"])
    ax4.grid(True, linestyle="--", alpha=0.4)
    ax4.set_xlim(0, 24)
    fig4.tight_layout()
    fig4.savefig("plot4_youngs_modulus.png", dpi=200, bbox_inches="tight")
    print("  ✓ Saved plot4_youngs_modulus.png")

    # =====================================================================
    # PLOT 5: Average Molecular Weight vs Time
    # =====================================================================
    fig5, ax5 = plt.subplots(figsize=(9, 5.5))
    Mn_avg = np.mean(results["Mn_history"], axis=1)
    ax5.fill_between(tw, Mn_avg / 1000, alpha=0.2, color="#9b5de5")
    ax5.plot(tw, Mn_avg / 1000, linewidth=2.5, color="#9b5de5",
             label="Avg. Mn")

    # Min/max envelope
    Mn_min = np.min(results["Mn_history"], axis=1) / 1000
    Mn_max = np.max(results["Mn_history"], axis=1) / 1000
    ax5.fill_between(tw, Mn_min, Mn_max, alpha=0.1, color="#9b5de5")

    ax5.set_xlabel("Time [weeks]", fontsize=12)
    ax5.set_ylabel("Molecular weight Mn [kg/mol]", fontsize=12)
    ax5.set_title("Number-Average Molecular Weight Evolution",
                   fontsize=14, fontweight="bold", pad=15)
    ax5.legend(fontsize=10, framealpha=0.3, edgecolor="#555",
               labels=["Average Mn", "Spatial range"])
    ax5.grid(True, linestyle="--", alpha=0.4)
    ax5.set_xlim(0, 24)
    fig5.tight_layout()
    fig5.savefig("plot5_molecular_weight.png", dpi=200, bbox_inches="tight")
    print("  ✓ Saved plot5_molecular_weight.png")

    plt.show()


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    """Run the full PLA scaffold degradation simulation and visualise results."""
    results = run_simulation()
    plot_results(results)


if __name__ == "__main__":
    main()
