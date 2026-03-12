"""
animate.py — Animated Degradation Visualisation
================================================
Creates a side-by-side animated view of the scaffold degrading:

  Top-left  : Water concentration profile
  Top-right : Porosity profile
  Bot-left  : Molecular weight profile
  Bot-right : Young's modulus profile

All four panels update simultaneously and a time label ticks upward.
Output is saved as a .gif file.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from mesh.scaffold_geometry import save_dpi, dark_theme


def create_animation(results: dict, filename: str = "scaffold_degradation.gif",
                     fps: int = 20, interval_ms: int = 50) -> None:
    """
    Build and save a four-panel animated GIF from simulation results.

    Parameters
    ----------
    results     : dict – output from run_simulation()
    filename    : str  – output file path
    fps         : int  – frames per second in the GIF
    interval_ms : int  – delay between frames in ms
    """
    # ── Style ──────────────────────────────────────────────────────────
    if dark_theme:
        plt.rcParams.update({
            "figure.facecolor": "#1a1a2e",
            "axes.facecolor":   "#16213e",
            "axes.edgecolor":   "#e0e0e0",
            "axes.labelcolor":  "#e0e0e0",
            "text.color":       "#e0e0e0",
            "xtick.color":      "#bbbbbb",
            "ytick.color":      "#bbbbbb",
            "font.family":      "sans-serif",
            "font.size":        10,
        })

    x_mm = results["x"] * 1e3
    tw   = results["times_weeks"]
    n_frames = len(tw)

    # Subsample if too many frames (aim for ~200 frames max)
    stride = max(1, n_frames // 200)
    idxs   = list(range(0, n_frames, stride))
    if idxs[-1] != n_frames - 1:
        idxs.append(n_frames - 1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("PLA Scaffold Degradation — Animated", fontsize=15,
                 fontweight="bold", y=0.97)

    titles  = ["Water Conc. [mol/L]", "Porosity [-]",
               "Mol. Weight [kg/mol]", "Young's Modulus [MPa]"]
    colours = ["#00f5d4", "#f15bb5", "#9b5de5", "#00bbf9"]
    ylims   = [
        (0, 60),
        (0.25, 1.05),
        (0, np.max(results["Mn_history"]) / 1000 * 1.1),
        (0, np.max(results["E_history"]) * 1.1),
    ]

    lines = []
    for ax, title, color, ylim in zip(axes.flat, titles, colours, ylims):
        ax.set_xlim(x_mm[0], x_mm[-1])
        ax.set_ylim(*ylim)
        ax.set_xlabel("Position [mm]", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.grid(True, ls="--", alpha=0.3)
        line, = ax.plot([], [], lw=2.2, color=color)
        lines.append(line)

    time_text = fig.text(0.5, 0.02, "", ha="center", fontsize=12,
                         fontweight="bold", color="#fee440")

    fig.tight_layout(rect=[0, 0.04, 1, 0.95])

    def init():
        for l in lines:
            l.set_data([], [])
        time_text.set_text("")
        return lines + [time_text]

    def update(frame_idx):
        i = idxs[frame_idx]
        lines[0].set_data(x_mm, results["Cw_history"][i] / 1000)
        lines[1].set_data(x_mm, results["phi_history"][i])
        lines[2].set_data(x_mm, results["Mn_history"][i] / 1000)
        lines[3].set_data(x_mm, results["E_history"][i])
        time_text.set_text(f"Week {tw[i]:.1f}")
        return lines + [time_text]

    anim = FuncAnimation(fig, update, init_func=init,
                         frames=len(idxs), interval=interval_ms,
                         blit=True, repeat=True)

    print(f"  Rendering {len(idxs)} frames → {filename} …")
    anim.save(filename, writer="pillow", fps=fps, dpi=120)
    print(f"  ✓ Saved {filename}")
    plt.close(fig)
