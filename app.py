"""
app.py — Interactive Streamlit Dashboard
=========================================
Launch with:  streamlit run app.py

Provides real-time parameter tuning with sliders and live plot
updates for the PLA scaffold degradation simulation.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))


# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="PolyKity — PLA Scaffold Simulator",
    page_icon="🦴",
    layout="wide",
)

# ============================================================================
# CUSTOM CSS
# ============================================================================

st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stApp { background: linear-gradient(135deg, #0e1117 0%, #1a1a2e 100%); }
    h1 { background: linear-gradient(90deg, #00f5d4, #00bbf9, #9b5de5);
         -webkit-background-clip: text; -webkit-text-fill-color: transparent;
         font-size: 2.2rem !important; }
    .stMetric label { color: #bbbbbb !important; }
    .stMetric [data-testid="stMetricValue"] { color: #00f5d4 !important; }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SIDEBAR — Parameter Controls
# ============================================================================

st.sidebar.title("🔬 Simulation Parameters")

st.sidebar.header("Scaffold Geometry")
thickness = st.sidebar.slider("Thickness [mm]", 0.5, 10.0, 2.0, 0.5)
num_nodes = st.sidebar.slider("Spatial nodes", 20, 100, 50, 10)
weeks = st.sidebar.slider("Duration [weeks]", 4, 52, 24, 4)

st.sidebar.header("Material Properties")
preset = st.sidebar.selectbox("Material Preset", ["PLA", "PLGA", "PCL", "Custom"])
if preset == "PLA":
    Dw_val, k_val, Mn_val, phi_val, E_val = 1e-12, 1e-4, 100000, 0.30, 3500.0
elif preset == "PLGA":
    Dw_val, k_val, Mn_val, phi_val, E_val = 5e-12, 5e-4, 50000, 0.35, 2000.0
elif preset == "PCL":
    Dw_val, k_val, Mn_val, phi_val, E_val = 2e-13, 2e-5, 80000, 0.25, 400.0
else:
    Dw_val, k_val, Mn_val, phi_val, E_val = 1e-12, 1e-4, 100000, 0.30, 3500.0

Dw_exp = st.sidebar.slider("D_w exponent (10^x m²/s)", -14, -10, int(np.log10(Dw_val)), 1)
k_exp  = st.sidebar.slider("k_hyd exponent (10^x)", -6, -2, int(np.log10(k_val)), 1)
Mn0    = st.sidebar.slider("Initial Mn [kg/mol]", 10, 200, int(Mn_val / 1000), 10) * 1000
phi0   = st.sidebar.slider("Initial porosity", 0.10, 0.70, phi_val, 0.05)
E0     = st.sidebar.slider("Initial E [MPa]", 100, 5000, int(E_val), 100)

st.sidebar.header("Environment")
temp_C = st.sidebar.slider("Temperature [°C]", 20, 60, 37, 1)
pH_init = st.sidebar.slider("Initial pH", 5.0, 8.0, 7.4, 0.1)

st.sidebar.header("Drug Release")
drug_on = st.sidebar.checkbox("Enable drug loading", True)

# ============================================================================
# TITLE
# ============================================================================

st.title("🦴 PolyKity — Biodegradable Scaffold Simulator")
st.caption("Interactive multi-physics simulation of polymer scaffold degradation "
           "for bone tissue engineering")

run_btn = st.button("▶  Run Simulation", type="primary", use_container_width=True)


# ============================================================================
# INLINE SIMULATION (no import of mesh/physics to avoid module-level globals)
# ============================================================================

@st.cache_data(show_spinner="Running simulation …")
def run_sim(L_m, N, weeks, Dw_0, k_hyd, Mn_0, phi_0, E_0, T_K, pH_0, drug_on):
    """Self-contained simulation for Streamlit (avoids module-level config)."""
    dx = L_m / (N - 1)
    x  = np.linspace(0, L_m, N)
    T_TOTAL = weeks * 7 * 24 * 3600
    dt = 50.0
    N_STEPS = int(T_TOTAL / dt)
    C_sat   = 55_500.0
    Mn_min  = 72.0
    chi_0, chi_max, k_cryst = 0.35, 0.70, 2e-8
    pH_min  = 3.0
    Ea_hyd  = 80000.0
    Ea_diff = 20000.0
    R_gas   = 8.314
    T_ref   = 310.15
    D_olig, Mn_sol, diss_rate = 5e-13, 5000.0, 1e-5
    D_drug, drug_rel_rate = 1e-13, 5e-7
    C_drug_0 = 100.0 if drug_on else 0.0
    E_fail = 500.0

    # Init
    C_w = np.zeros(N); C_w[0] = C_sat; C_w[-1] = C_sat
    Mn = np.full(N, Mn_0); phi = np.full(N, phi_0); E = np.full(N, E_0)
    pH = np.full(N, pH_0); chi = np.full(N, chi_0)
    C_olig = np.zeros(N); C_drug = np.full(N, C_drug_0)

    save_int = max(1, N_STEPS // 300)
    times, Cw_h, Mn_h, phi_h, E_h, pH_h, chi_h = [0.0], [C_w.copy()], [Mn.copy()], [phi.copy()], [E.copy()], [pH.copy()], [chi.copy()]
    Colig_h, Cdrug_h, ml_h, dr_h = [C_olig.copy()], [C_drug.copy()], [0.0], [0.0]
    snap_Cw = {0: C_w.copy()}
    fail_wk = None

    arr_h = np.exp(-Ea_hyd / R_gas * (1.0/T_K - 1.0/T_ref)) if T_K != T_ref else 1.0
    arr_d = np.exp(-Ea_diff / R_gas * (1.0/T_K - 1.0/T_ref)) if T_K != T_ref else 1.0

    for step in range(1, N_STEPS + 1):
        t = step * dt
        # Diffusion
        D_eff = Dw_0 * (phi / phi_0)**1.5 * (1.0 - chi) * arr_d
        C_new = C_w.copy()
        for i in range(1, N-1):
            Dr = 0.5*(D_eff[i]+D_eff[i+1]); Dl = 0.5*(D_eff[i]+D_eff[i-1])
            C_new[i] = C_w[i] + dt*(Dr*(C_w[i+1]-C_w[i])-Dl*(C_w[i]-C_w[i-1]))/dx**2
        C_new[0] = C_sat; C_new[-1] = C_sat
        np.clip(C_new, 0, C_sat, out=C_new); C_w = C_new

        # Hydrolysis
        R = k_hyd * (C_w/1000) * (Mn_0/Mn) * np.power(10.0, np.clip(pH_0-pH,0,4)) * (1.0-chi) * arr_h
        pH = pH - 5e-7 * R * dt; np.clip(pH, pH_min, pH_0, out=pH)
        chi = chi + k_cryst*(chi_max-chi)*(1.0-Mn/Mn_0)*dt; np.clip(chi, 0, chi_max, out=chi)
        Mn = Mn - 1e-6*Mn*R*dt; np.clip(Mn, Mn_min, Mn_0, out=Mn)
        ratio = Mn/Mn_0; phi = phi_0 + (1-phi_0)*(1-ratio**2); np.clip(phi, phi_0, 1.0, out=phi)

        # Oligomers
        src = np.zeros(N)
        mask = Mn < Mn_sol
        src[mask] = diss_rate*(1.0-Mn[mask]/Mn_sol)*(C_w[mask]/C_sat)
        De_o = D_olig * phi**1.5
        Co = C_olig.copy()
        for i in range(1, N-1):
            Dr = 0.5*(De_o[i]+De_o[i+1]); Dl = 0.5*(De_o[i]+De_o[i-1])
            Co[i] = C_olig[i]+dt*((Dr*(C_olig[i+1]-C_olig[i])-Dl*(C_olig[i]-C_olig[i-1]))/dx**2 + src[i])
        Co[0]=0; Co[-1]=0; np.clip(Co, 0, None, out=Co); C_olig = Co

        # Drug
        if drug_on:
            De_d = D_drug*(phi/phi_0)**1.5
            Cd = C_drug.copy()
            for i in range(1, N-1):
                Dr = 0.5*(De_d[i]+De_d[i+1]); Dl = 0.5*(De_d[i]+De_d[i-1])
                pd = (phi[i]-phi_0)/(1.0-phi_0+1e-12)
                Cd[i] = C_drug[i]+dt*((Dr*(C_drug[i+1]-C_drug[i])-Dl*(C_drug[i]-C_drug[i-1]))/dx**2 - drug_rel_rate*pd*C_drug[i])
            Cd[0]=0; Cd[-1]=0; np.clip(Cd, 0, None, out=Cd); C_drug = Cd

        # Mechanics
        E = E_0*(Mn/Mn_0)**0.5*(1-phi)**2; np.clip(E, 0, E_0, out=E)
        if fail_wk is None and np.mean(E) < E_fail:
            fail_wk = t/(7*24*3600)

        # Save
        cw = t/(7*24*3600)
        if step % save_int == 0 or step == N_STEPS:
            times.append(t); Cw_h.append(C_w.copy()); Mn_h.append(Mn.copy())
            phi_h.append(phi.copy()); E_h.append(E.copy()); pH_h.append(pH.copy())
            chi_h.append(chi.copy()); Colig_h.append(C_olig.copy()); Cdrug_h.append(C_drug.copy())
            si = 1-phi_0; sc = (1-phi)*(Mn/Mn_0); ml = (1-np.mean(sc)/si)*100
            ml_h.append(max(ml, 0.0))
            dr_h.append((1-np.mean(C_drug)/C_drug_0)*100 if drug_on and C_drug_0>0 else 0.0)
        for w in [0,4,8,12,24]:
            if w not in snap_Cw and cw >= w:
                snap_Cw[w] = C_w.copy()

    tw = np.array(times)/(7*24*3600)
    return dict(
        x=x, times_weeks=tw,
        Cw_history=np.array(Cw_h), Mn_history=np.array(Mn_h),
        phi_history=np.array(phi_h), E_history=np.array(E_h),
        pH_history=np.array(pH_h), chi_history=np.array(chi_h),
        Colig_history=np.array(Colig_h), Cdrug_history=np.array(Cdrug_h),
        mass_loss=np.array(ml_h), drug_release=np.array(dr_h),
        week_snapshots_Cw=snap_Cw, failure_week=fail_wk, drug_enabled=drug_on,
    )


# ============================================================================
# PLOTTING HELPERS (inline for Streamlit — returns fig)
# ============================================================================

def _style():
    plt.rcParams.update({
        "figure.facecolor": "#1a1a2e", "axes.facecolor": "#16213e",
        "axes.edgecolor": "#e0e0e0", "axes.labelcolor": "#e0e0e0",
        "text.color": "#e0e0e0", "xtick.color": "#bbb", "ytick.color": "#bbb",
        "grid.color": "#2a2a4a", "grid.alpha": 0.5,
        "font.family": "sans-serif", "font.size": 10,
    })

CLR = ["#00f5d4","#00bbf9","#9b5de5","#f15bb5","#fee440","#ff6b6b","#4ecdc4"]

def fig_water(r):
    _style(); x_mm = r["x"]*1e3; fig,ax = plt.subplots(figsize=(7,4))
    for i,w in enumerate([0,4,8,12,24]):
        if w in r["week_snapshots_Cw"]:
            ax.plot(x_mm, r["week_snapshots_Cw"][w]/1000, lw=2, color=CLR[i], label=f"Wk {w}")
    ax.set(xlabel="Position [mm]", ylabel="[mol/L]"); ax.set_title("Water Profiles", fontweight="bold")
    ax.legend(fontsize=8, ncol=5, loc="lower center", framealpha=0.3); ax.grid(True,ls="--",alpha=0.3)
    fig.tight_layout(); return fig

def fig_porosity(r):
    _style(); fig,ax = plt.subplots(figsize=(7,4))
    tw = r["times_weeks"]; x_mm = r["x"]*1e3
    im=ax.imshow(r["phi_history"].T, aspect="auto", origin="lower",
                 extent=[tw[0],tw[-1],x_mm[0],x_mm[-1]], cmap="magma", vmin=0.25, vmax=1.0, interpolation="bilinear")
    cb=fig.colorbar(im,ax=ax,label="φ",pad=0.02); cb.ax.yaxis.label.set_color("#e0e0e0"); cb.ax.tick_params(colors="#bbb")
    ax.set(xlabel="Time [weeks]", ylabel="Position [mm]"); ax.set_title("Porosity Heatmap", fontweight="bold")
    fig.tight_layout(); return fig

def fig_mass(r):
    _style(); fig,ax = plt.subplots(figsize=(7,4)); tw = r["times_weeks"]
    ax.fill_between(tw, r["mass_loss"], alpha=0.25, color="#f15bb5")
    ax.plot(tw, r["mass_loss"], lw=2.5, color="#f15bb5")
    ax.set(xlabel="Time [weeks]", ylabel="Mass loss [%]"); ax.set_title("Mass Loss", fontweight="bold")
    ax.grid(True,ls="--",alpha=0.3); fig.tight_layout(); return fig

def fig_modulus(r):
    _style(); fig,ax = plt.subplots(figsize=(7,4)); tw = r["times_weeks"]
    Ea = np.mean(r["E_history"],1); Ei = np.min(r["E_history"],1); Ex = np.max(r["E_history"],1)
    ax.fill_between(tw, Ei, Ex, alpha=0.12, color="#00bbf9")
    ax.plot(tw, Ea, lw=2.5, color="#00bbf9", label="Avg E")
    if r.get("failure_week") is not None:
        ax.axhline(500, color="#ff6b6b", ls=":", lw=1.5, label="Failure")
        ax.axvline(r["failure_week"], color="#ff6b6b", ls=":", lw=1, alpha=0.5)
    ax.set(xlabel="Time [weeks]", ylabel="E [MPa]"); ax.set_title("Young's Modulus", fontweight="bold")
    ax.legend(fontsize=8, framealpha=0.3); ax.grid(True,ls="--",alpha=0.3); fig.tight_layout(); return fig

def fig_mn(r):
    _style(); fig,ax = plt.subplots(figsize=(7,4)); tw = r["times_weeks"]
    Ma = np.mean(r["Mn_history"],1)/1000; Mi = np.min(r["Mn_history"],1)/1000; Mx = np.max(r["Mn_history"],1)/1000
    ax.fill_between(tw, Mi, Mx, alpha=0.12, color="#9b5de5")
    ax.plot(tw, Ma, lw=2.5, color="#9b5de5")
    ax.set(xlabel="Time [weeks]", ylabel="Mn [kg/mol]"); ax.set_title("Molecular Weight", fontweight="bold")
    ax.grid(True,ls="--",alpha=0.3); fig.tight_layout(); return fig

def fig_pH(r):
    _style(); fig,ax = plt.subplots(figsize=(7,4)); tw = r["times_weeks"]
    pa = np.mean(r["pH_history"],1); pi = np.min(r["pH_history"],1); px = np.max(r["pH_history"],1)
    ax.fill_between(tw, pi, px, alpha=0.15, color="#ff6b6b")
    ax.plot(tw, pa, lw=2.5, color="#ff6b6b")
    ax.set(xlabel="Time [weeks]", ylabel="pH"); ax.set_title("pH Evolution", fontweight="bold")
    ax.grid(True,ls="--",alpha=0.3); fig.tight_layout(); return fig

def fig_chi(r):
    _style(); fig,ax = plt.subplots(figsize=(7,4)); tw = r["times_weeks"]
    ca = np.mean(r["chi_history"],1); ci = np.min(r["chi_history"],1); cx = np.max(r["chi_history"],1)
    ax.fill_between(tw, ci, cx, alpha=0.15, color="#4ecdc4")
    ax.plot(tw, ca, lw=2.5, color="#4ecdc4")
    ax.set(xlabel="Time [weeks]", ylabel="χ"); ax.set_title("Crystallinity", fontweight="bold")
    ax.grid(True,ls="--",alpha=0.3); fig.tight_layout(); return fig

def fig_drug(r):
    _style(); fig,ax = plt.subplots(figsize=(7,4)); tw = r["times_weeks"]
    ax.fill_between(tw, r["drug_release"], alpha=0.2, color="#fee440")
    ax.plot(tw, r["drug_release"], lw=2.5, color="#fee440")
    ax.set(xlabel="Time [weeks]", ylabel="Release [%]"); ax.set_title("Drug Release", fontweight="bold")
    ax.grid(True,ls="--",alpha=0.3); fig.tight_layout(); return fig


# ============================================================================
# RUN
# ============================================================================

if run_btn:
    L_m = thickness / 1000.0
    T_K = temp_C + 273.15
    Dw_0 = 10.0 ** Dw_exp
    k_hyd_val = 10.0 ** k_exp

    results = run_sim(L_m, num_nodes, weeks, Dw_0, k_hyd_val,
                      float(Mn0), phi0, float(E0), T_K, pH_init, drug_on)

    # ── Metrics row ────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final Mass Loss", f"{results['mass_loss'][-1]:.1f}%")
    c2.metric("Final Avg E", f"{np.mean(results['E_history'][-1]):.0f} MPa")
    c3.metric("Final Avg Mn", f"{np.mean(results['Mn_history'][-1])/1000:.1f} kg/mol")
    if results["failure_week"] is not None:
        c4.metric("⚠ Failure Week", f"{results['failure_week']:.1f}")
    else:
        c4.metric("Status", "✓ Survived")

    # ── Plots ──────────────────────────────────────────────────────────
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(fig_water(results))
        st.pyplot(fig_mass(results))
        st.pyplot(fig_mn(results))
        st.pyplot(fig_pH(results))
    with col2:
        st.pyplot(fig_porosity(results))
        st.pyplot(fig_modulus(results))
        st.pyplot(fig_chi(results))
        if drug_on:
            st.pyplot(fig_drug(results))

    plt.close("all")

else:
    st.info("👆  Adjust parameters in the sidebar, then click **Run Simulation**.")

    # ── Feature list ───────────────────────────────────────────────────
    st.markdown("""
    ### Simulation Features
    | Module | Description |
    |--------|-------------|
    | 💧 Water Diffusion | Fick's 2nd Law with Arrhenius + crystallinity barrier |
    | ⚗️ Hydrolysis | Autocatalytic ester scission with acid-pH feedback |
    | 📉 Molecular Weight | Chain scission kinetics with solubility threshold |
    | 🕳️ Porosity | Quadratic Mn-dependent void evolution |
    | 💪 Mechanics | Gibson-Ashby foam scaling + failure detection |
    | 🧪 Crystallinity | Chemi-crystallisation (self-limiting feedback) |
    | 🔬 Oligomer Transport | Soluble fragment diffusion + surface washout |
    | 💊 Drug Release | Degradation-triggered payload delivery |

    ### Material Presets
    | Material | Degradation Time | Typical Use |
    |----------|-----------------|-------------|
    | **PLA** | 6–24 months | Bone screws, scaffolds |
    | **PLGA** | 1–6 months | Drug delivery, sutures |
    | **PCL** | 2–4 years | Long-term implants |
    """)
