"""
time_stepping.py — Coupled Multi-Physics Time-Stepping Loop
============================================================
Orchestrates **all** physics modules per time step:

  1. Effective diffusivity       (diffusion)
  2. Water concentration         (diffusion — Fick's 2nd law)
  3. Hydrolysis rate             (hydrolysis — with pH, χ, Arrhenius)
  4. pH update                   (hydrolysis)
  5. Crystallinity update        (hydrolysis)
  6. Molecular weight update     (hydrolysis)
  7. Porosity update             (hydrolysis)
  8. Oligomer source + diffusion (oligomer_transport)
  9. Drug release + diffusion    (drug_release)
 10. Young's modulus             (mechanics)
 11. Failure check               (mechanics)
"""

import numpy as np

from mesh.scaffold_geometry import (
    N, dt, N_STEPS, WEEKS, C_water_sat,
    create_initial_fields, drug_enabled, C_drug_0,
    snapshot_weeks, E_failure,
)
from physics.diffusion import diffusion_coefficient, step_water_diffusion
from physics.hydrolysis import (
    hydrolysis_rate, step_molecular_weight,
    update_pH, update_crystallinity, update_porosity,
)
from physics.oligomer_transport import oligomer_source, step_oligomer_diffusion
from physics.drug_release import step_drug_release, cumulative_release_pct
from physics.mechanics import update_youngs_modulus, compute_mass_loss, check_failure


# ============================================================================
# Main solver
# ============================================================================

def run_simulation() -> dict:
    """
    Execute the full coupled simulation over the configured time span.

    Returns
    -------
    results : dict with all field histories and metadata.
    """
    print("=" * 65)
    print("  PLA Scaffold Degradation Simulation  (Enhanced)")
    print(f"  Scaffold: 2 mm  |  {N} nodes  |  {WEEKS} weeks")
    print(f"  Physics : diffusion · hydrolysis · pH · crystallinity")
    print(f"            oligomers · drug release · mechanics")
    print("=" * 65)

    # ── Initialise ─────────────────────────────────────────────────────
    f = create_initial_fields()
    C_w, Mn, phi, E = f["C_w"], f["Mn"], f["phi"], f["E"]
    pH, chi         = f["pH"], f["chi"]
    C_olig, C_drug  = f["C_olig"], f["C_drug"]

    # ── Snapshot storage ───────────────────────────────────────────────
    save_interval = max(1, N_STEPS // 500)

    times_saved       = [0.0]
    Cw_hist           = [C_w.copy()]
    Mn_hist           = [Mn.copy()]
    phi_hist          = [phi.copy()]
    E_hist            = [E.copy()]
    pH_hist           = [pH.copy()]
    chi_hist          = [chi.copy()]
    Colig_hist        = [C_olig.copy()]
    Cdrug_hist        = [C_drug.copy()]
    mass_loss_hist    = [0.0]
    drug_release_hist = [0.0]

    week_snap_Cw = {0: C_w.copy()}

    failure_time_weeks = None

    # ── Console header ─────────────────────────────────────────────────
    print(f"\nAdvancing {N_STEPS:,} steps  (dt = {dt} s) …")
    hdr = (f"{'Wk':>4s}  {'Mn':>8s}  {'φ':>6s}  {'E':>7s}  "
           f"{'pH':>5s}  {'χ':>5s}  {'Loss%':>6s}")
    if drug_enabled:
        hdr += f"  {'Drug%':>6s}"
    print(hdr)
    print("-" * len(hdr))
    last_printed_week = -1

    # ── Time loop ──────────────────────────────────────────────────────
    for step in range(1, N_STEPS + 1):
        t = step * dt

        # 1-2) Water diffusion
        D_eff = diffusion_coefficient(phi, chi)
        C_w   = step_water_diffusion(C_w, D_eff, dt)

        # 3) Hydrolysis rate (depends on water, Mn, pH, crystallinity)
        R_hyd = hydrolysis_rate(C_w, Mn, pH, chi)

        # 4) pH
        pH = update_pH(pH, R_hyd, dt)

        # 5) Crystallinity
        chi = update_crystallinity(chi, Mn, dt)

        # 6) Molecular weight
        Mn = step_molecular_weight(Mn, R_hyd, dt)

        # 7) Porosity
        phi = update_porosity(Mn)

        # 8) Oligomer transport
        src = oligomer_source(Mn, C_w)
        C_olig = step_oligomer_diffusion(C_olig, src, phi, dt)

        # 9) Drug release
        if drug_enabled:
            C_drug = step_drug_release(C_drug, phi, dt)

        # 10) Mechanical properties
        E = update_youngs_modulus(Mn, phi)

        # 11) Failure check
        if failure_time_weeks is None and check_failure(E):
            failure_time_weeks = t / (7 * 24 * 3600)
            print(f"\n  ⚠  STRUCTURAL FAILURE at week {failure_time_weeks:.1f}"
                  f"  (avg E < {E_failure} MPa)\n")

        # ── Snapshots ──────────────────────────────────────────────────
        if step % save_interval == 0 or step == N_STEPS:
            times_saved.append(t)
            Cw_hist.append(C_w.copy())
            Mn_hist.append(Mn.copy())
            phi_hist.append(phi.copy())
            E_hist.append(E.copy())
            pH_hist.append(pH.copy())
            chi_hist.append(chi.copy())
            Colig_hist.append(C_olig.copy())
            Cdrug_hist.append(C_drug.copy())
            mass_loss_hist.append(compute_mass_loss(Mn, phi))
            drug_release_hist.append(
                cumulative_release_pct(C_drug, C_drug_0) if drug_enabled else 0.0
            )

        # Week snapshots for water profiles
        current_week = t / (7 * 24 * 3600)
        for w in snapshot_weeks:
            if w not in week_snap_Cw and current_week >= w:
                week_snap_Cw[w] = C_w.copy()

        # Console progress
        week_int = int(current_week)
        if week_int > last_printed_week and week_int % 4 == 0:
            last_printed_week = week_int
            ml = compute_mass_loss(Mn, phi)
            row = (f"{week_int:>4d}  {np.mean(Mn):>8.0f}  "
                   f"{np.mean(phi):>6.3f}  {np.mean(E):>7.1f}  "
                   f"{np.mean(pH):>5.2f}  {np.mean(chi):>5.3f}  "
                   f"{ml:>6.2f}")
            if drug_enabled:
                dr = cumulative_release_pct(C_drug, C_drug_0)
                row += f"  {dr:>6.1f}"
            print(row)

    print("-" * len(hdr))
    if failure_time_weeks is not None:
        print(f"  ⚠  Failure occurred at week {failure_time_weeks:.1f}")
    else:
        print(f"  ✓  Scaffold survived {WEEKS} weeks (avg E = {np.mean(E):.0f} MPa)")
    print("Simulation complete.\n")

    # ── Package results ────────────────────────────────────────────────
    from mesh.scaffold_geometry import x

    times_saved = np.array(times_saved)
    return {
        "x":               x,
        "times_weeks":     times_saved / (7 * 24 * 3600),
        "Cw_history":      np.array(Cw_hist),
        "Mn_history":      np.array(Mn_hist),
        "phi_history":     np.array(phi_hist),
        "E_history":       np.array(E_hist),
        "pH_history":      np.array(pH_hist),
        "chi_history":     np.array(chi_hist),
        "Colig_history":   np.array(Colig_hist),
        "Cdrug_history":   np.array(Cdrug_hist),
        "mass_loss":       np.array(mass_loss_hist),
        "drug_release":    np.array(drug_release_hist),
        "week_snapshots_Cw": week_snap_Cw,
        "failure_week":    failure_time_weeks,
        "drug_enabled":    drug_enabled,
    }
