"""
visualize.py — Post-Processing Visualisation (9 Plots)
======================================================
Generates publication-quality dark-themed plots from simulation results:

  1. Water concentration profiles (selected weeks)
  2. Porosity heatmap (space × time)
  3. Mass loss % vs time
  4. Young's modulus vs time (avg + envelope)
  5. Molecular weight vs time (avg + range)
  6. pH evolution vs time
  7. Crystallinity vs time
  8. Oligomer concentration heatmap
  9. Drug release profile vs time (if enabled)
"""

import numpy as np
import matplotlib.pyplot as plt

from mesh.scaffold_geometry import save_dpi, dark_theme


# ============================================================================
# Styling
# ============================================================================

def _apply_style():
    if dark_theme:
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
    else:
        plt.rcParams.update({"font.family": "sans-serif", "font.size": 11})


_C = ["#00f5d4", "#00bbf9", "#9b5de5", "#f15bb5", "#fee440",
      "#ff6b6b", "#4ecdc4", "#45b7d1", "#96ceb4"]


# ============================================================================
# 1. Water Concentration Profiles
# ============================================================================

def plot_water_profiles(r: dict) -> plt.Figure:
    x_mm = r["x"] * 1e3
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, w in enumerate([0, 4, 8, 12, 24]):
        p = r["week_snapshots_Cw"][w]
        ax.plot(x_mm, p / 1000, lw=2.2, color=_C[i], label=f"Week {w}",
                marker="o", ms=3, markevery=5)
    ax.set(xlabel="Position [mm]", ylabel="Water conc. [mol/L]")
    ax.set_title("Water Diffusion Profiles", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="lower center", ncol=5, fontsize=9, framealpha=0.3)
    ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    return fig


# ============================================================================
# 2. Porosity Heatmap
# ============================================================================

def plot_porosity_heatmap(r: dict) -> plt.Figure:
    x_mm, tw = r["x"] * 1e3, r["times_weeks"]
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(r["phi_history"].T, aspect="auto", origin="lower",
                   extent=[tw[0], tw[-1], x_mm[0], x_mm[-1]],
                   cmap="magma", vmin=0.3, vmax=1.0, interpolation="bilinear")
    cb = fig.colorbar(im, ax=ax, label="Porosity [-]", pad=0.02)
    if dark_theme:
        cb.ax.yaxis.label.set_color("#e0e0e0")
        cb.ax.tick_params(colors="#bbb")
    ax.set(xlabel="Time [weeks]", ylabel="Position [mm]")
    ax.set_title("Porosity Evolution", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig


# ============================================================================
# 3. Mass Loss
# ============================================================================

def plot_mass_loss(r: dict) -> plt.Figure:
    tw = r["times_weeks"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.fill_between(tw, r["mass_loss"], alpha=0.25, color="#f15bb5")
    ax.plot(tw, r["mass_loss"], lw=2.5, color="#f15bb5", label="Mass loss")
    ax.set(xlabel="Time [weeks]", ylabel="Mass loss [%]", xlim=(0, tw[-1]))
    ax.set_title("Cumulative Mass Loss", fontsize=14, fontweight="bold", pad=12)
    ax.legend(fontsize=10, framealpha=0.3)
    ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    return fig


# ============================================================================
# 4. Young's Modulus
# ============================================================================

def plot_youngs_modulus(r: dict) -> plt.Figure:
    tw = r["times_weeks"]
    E_avg = np.mean(r["E_history"], axis=1)
    E_min = np.min(r["E_history"], axis=1)
    E_max = np.max(r["E_history"], axis=1)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.fill_between(tw, E_min, E_max, alpha=0.12, color="#00bbf9", label="Min–Max")
    ax.fill_between(tw, E_avg, alpha=0.2, color="#00bbf9")
    ax.plot(tw, E_avg, lw=2.5, color="#00bbf9", label="Average E")
    # Failure threshold line
    if r.get("failure_week") is not None:
        from mesh.scaffold_geometry import E_failure
        ax.axhline(E_failure, color="#ff6b6b", ls=":", lw=1.5, alpha=0.8,
                   label=f"Failure ({E_failure} MPa)")
        ax.axvline(r["failure_week"], color="#ff6b6b", ls=":", lw=1, alpha=0.5)
    ax.set(xlabel="Time [weeks]", ylabel="Young's modulus [MPa]", xlim=(0, tw[-1]))
    ax.set_title("Mechanical Stiffness Degradation", fontsize=14, fontweight="bold", pad=12)
    ax.legend(fontsize=9, framealpha=0.3)
    ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    return fig


# ============================================================================
# 5. Molecular Weight
# ============================================================================

def plot_molecular_weight(r: dict) -> plt.Figure:
    tw = r["times_weeks"]
    Mn_avg = np.mean(r["Mn_history"], axis=1) / 1000
    Mn_min = np.min(r["Mn_history"], axis=1) / 1000
    Mn_max = np.max(r["Mn_history"], axis=1) / 1000
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.fill_between(tw, Mn_min, Mn_max, alpha=0.12, color="#9b5de5", label="Spatial range")
    ax.plot(tw, Mn_avg, lw=2.5, color="#9b5de5", label="Average Mn")
    ax.set(xlabel="Time [weeks]", ylabel="Mn [kg/mol]", xlim=(0, tw[-1]))
    ax.set_title("Molecular Weight Evolution", fontsize=14, fontweight="bold", pad=12)
    ax.legend(fontsize=10, framealpha=0.3)
    ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    return fig


# ============================================================================
# 6. pH Evolution
# ============================================================================

def plot_pH(r: dict) -> plt.Figure:
    tw = r["times_weeks"]
    pH_avg = np.mean(r["pH_history"], axis=1)
    pH_min = np.min(r["pH_history"], axis=1)
    pH_max = np.max(r["pH_history"], axis=1)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.fill_between(tw, pH_min, pH_max, alpha=0.15, color="#ff6b6b", label="Range")
    ax.plot(tw, pH_avg, lw=2.5, color="#ff6b6b", label="Average pH")
    ax.set(xlabel="Time [weeks]", ylabel="pH", xlim=(0, tw[-1]))
    ax.set_title("Local pH Evolution (Acid Autocatalysis)", fontsize=14, fontweight="bold", pad=12)
    ax.legend(fontsize=10, framealpha=0.3)
    ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    return fig


# ============================================================================
# 7. Crystallinity
# ============================================================================

def plot_crystallinity(r: dict) -> plt.Figure:
    tw = r["times_weeks"]
    chi_avg = np.mean(r["chi_history"], axis=1)
    chi_min = np.min(r["chi_history"], axis=1)
    chi_max = np.max(r["chi_history"], axis=1)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.fill_between(tw, chi_min, chi_max, alpha=0.15, color="#4ecdc4", label="Range")
    ax.plot(tw, chi_avg, lw=2.5, color="#4ecdc4", label="Average χ")
    ax.set(xlabel="Time [weeks]", ylabel="Crystallinity [-]", xlim=(0, tw[-1]))
    ax.set_title("Crystallinity Evolution (Chemi-Crystallisation)",
                 fontsize=14, fontweight="bold", pad=12)
    ax.legend(fontsize=10, framealpha=0.3)
    ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    return fig


# ============================================================================
# 8. Oligomer Heatmap
# ============================================================================

def plot_oligomer_heatmap(r: dict) -> plt.Figure:
    x_mm, tw = r["x"] * 1e3, r["times_weeks"]
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(r["Colig_history"].T, aspect="auto", origin="lower",
                   extent=[tw[0], tw[-1], x_mm[0], x_mm[-1]],
                   cmap="inferno", interpolation="bilinear")
    cb = fig.colorbar(im, ax=ax, label="Oligomer conc. [mol/m³]", pad=0.02)
    if dark_theme:
        cb.ax.yaxis.label.set_color("#e0e0e0")
        cb.ax.tick_params(colors="#bbb")
    ax.set(xlabel="Time [weeks]", ylabel="Position [mm]")
    ax.set_title("Soluble Oligomer Transport", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig


# ============================================================================
# 9. Drug Release (optional)
# ============================================================================

def plot_drug_release(r: dict) -> plt.Figure:
    tw = r["times_weeks"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.fill_between(tw, r["drug_release"], alpha=0.2, color="#fee440")
    ax.plot(tw, r["drug_release"], lw=2.5, color="#fee440", label="Drug released")
    ax.set(xlabel="Time [weeks]", ylabel="Drug release [%]", xlim=(0, tw[-1]))
    ax.set_title("Cumulative Drug Release Profile", fontsize=14, fontweight="bold", pad=12)
    ax.legend(fontsize=10, framealpha=0.3)
    ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    return fig


# ============================================================================
# Master function
# ============================================================================

def plot_all(results: dict, save: bool = True, show: bool = True):
    """Generate and optionally save all simulation plots."""
    _apply_style()

    figs = {
        "plot1_water_concentration.png": plot_water_profiles(results),
        "plot2_porosity_heatmap.png":    plot_porosity_heatmap(results),
        "plot3_mass_loss.png":           plot_mass_loss(results),
        "plot4_youngs_modulus.png":      plot_youngs_modulus(results),
        "plot5_molecular_weight.png":    plot_molecular_weight(results),
        "plot6_pH_evolution.png":        plot_pH(results),
        "plot7_crystallinity.png":       plot_crystallinity(results),
        "plot8_oligomer_heatmap.png":    plot_oligomer_heatmap(results),
    }

    if results.get("drug_enabled"):
        figs["plot9_drug_release.png"] = plot_drug_release(results)

    if save:
        for fname, fig in figs.items():
            fig.savefig(fname, dpi=save_dpi, bbox_inches="tight")
            print(f"  ✓ Saved {fname}")

    if show:
        plt.show()

    return figs
