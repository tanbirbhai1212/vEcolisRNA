"""
Run and plot the stringent response simulation using odeint
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from vivarium.core.composer import Composite
from vivarium.core.engine import Engine

from stringent_responses import StringentResponseProcess


def run_stringent_response_simulation(
    total_time=100.0,
    ppgpp_timeline=None,
    params=None,
):
    # Create the process
    proc_params = params or {}
    proc = StringentResponseProcess(proc_params)

    # Set up composite
    processes = {"stringent_response": proc}
    topology = {
        "stringent_response": {
            "bulk": ("bulk",),
            "sigma_state": ("sigma_state",),
            "rnap_state": ("rnap_state",),
        }
    }

    # Initial state
    initial_state = {
        "bulk": {"ppGpp": 0.1},
        "sigma_state": {
            "sigma70": proc.parameters["sigma70_init"],
            "sigmaS": proc.parameters["sigmaS_init"],
        },
        "rnap_state": {
            "RNAP_total": proc.parameters["RNAP_total"],
            "E_free": 0.0,
            "E_sigma70": 0.0,
            "E_sigmaS": 0.0,
            "RNAP_rRNA": proc.parameters["RNAP_rRNA_growth"],
            "f_sigma70": 0.0,
            "f_sigmaS": 0.0,
            "response_sigmaS": 1.0,
        },
    }

    composite = Composite({
        "processes": processes,
        "topology": topology,
        "state": initial_state,
    })

    # Use the correct Engine emitter argument; omit unsupported emit_step
    emitter_cfg = {"type": "timeseries"}
    sim = Engine(
        composite=composite,
        emitter=emitter_cfg,
    )

    # Warm-up micro-step so we get an initial emission and the ODEs move off exact equilibrium
    sim.update(100)

    # Run simulation with ppGpp changes if provided
    if ppgpp_timeline:
        last_time = 0.0
        for time_point, ppgpp_value in ppgpp_timeline:
            duration = time_point - last_time
            if duration > 0:
                sim.update(duration)
            sim.state["bulk"]["ppGpp"] = float(ppgpp_value)
            last_time = time_point

        if last_time < total_time:
            sim.update(total_time - last_time)
    else:
        sim.update(total_time)

    data = sim.emitter.get_timeseries()
    return data


def extract_timeseries(data):
    """Extract and organize timeseries data from various emitter layouts."""
    import numpy as np

    time = np.array(data.get("time", []))
    if time.size == 0:
        print("ERROR: No time data found!")
        return None

    result = {"time": time}

    def series_for(path_tuple=None, store_name=None, key_name=None):
        n = len(time)

        # Case A: flat tuple key in top-level dict
        if path_tuple is not None and path_tuple in data:
            arr = np.asarray(data[path_tuple])
            return arr if arr.size == n else np.full(n, np.nan)

        # Case B: nested dict where data[store_name][key_name] is already a list/array
        store = data.get(store_name, None)
        if isinstance(store, dict):
            if key_name in store and isinstance(store[key_name], (list, tuple, np.ndarray)):
                arr = np.asarray(store[key_name])
                return arr if arr.size == n else np.full(n, np.nan)

            # Case C: dict keyed by time values
            values = []
            for t in time:
                val = store.get(t, None)
                if isinstance(val, dict):
                    values.append(val.get(key_name, np.nan))
                else:
                    values.append(np.nan)
            return np.asarray(values)

        # Fallback
        return np.full(n, np.nan)

    # Try in order: flat tuple, nested arrays, time-indexed dict
    result["ppGpp"] = series_for(("bulk", "ppGpp"), "bulk", "ppGpp")

    # Sigma factors
    result["sigma70"] = series_for(("sigma_state", "sigma70"), "sigma_state", "sigma70")
    result["sigmaS"] = series_for(("sigma_state", "sigmaS"), "sigma_state", "sigmaS")

    # RNAP states
    for key in [
        "E_free", "E_sigma70", "E_sigmaS", "RNAP_rRNA", "RNAP_total",
        "f_sigma70", "f_sigmaS", "response_sigmaS",
    ]:
        result[key] = series_for(("rnap_state", key), "rnap_state", key)

    valid_count = int(np.sum(~np.isnan(result["ppGpp"])))
    print(f"Extracted {valid_count}/{len(time)} valid data points")
    if valid_count == 0:
        print("WARNING: No valid data extracted! Check emitter layout or topology names.")
    return result


def plot_stringent_response(timeseries, out_dir="out/stringent_response"):
    """
    Create comprehensive plots of the stringent response simulation.
    """
    if timeseries is None:
        print("ERROR: Cannot plot - timeseries is None")
        return
    
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    time_min = timeseries["time"] / 60.0  # Convert to minutes
    
    # Set style for better-looking plots
    plt.style.use('seaborn-v0_8-darkgrid')
    colors = {
        'ppgpp': '#2E86AB',
        'rnap_rrna': '#A23B72',
        'e_available': '#F18F01',
        'rnap_total': '#C73E1D',
        'e_free': '#6C757D',
        'e_sigma70': '#06A77D',
        'e_sigmas': '#D62828',
        'f_sigma70': '#4361EE',
        'f_sigmas': '#F77F00'
    }
    
    # Figure 1: ppGpp and RNAP allocation
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # ppGpp
    axes[0].plot(time_min, timeseries["ppGpp"], color=colors['ppgpp'], 
                 linewidth=2.5, alpha=0.8)
    axes[0].fill_between(time_min, timeseries["ppGpp"], alpha=0.2, color=colors['ppgpp'])
    axes[0].set_ylabel("ppGpp (a.u.)", fontsize=13, fontweight='bold')
    axes[0].set_title("Stringent Response Dynamics", fontsize=15, fontweight='bold', pad=15)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)
    
    # RNAP allocation
    E_available = timeseries["RNAP_total"] - timeseries["RNAP_rRNA"]
    axes[1].plot(time_min, timeseries["RNAP_rRNA"], color=colors['rnap_rrna'], 
                 label="RNAP on rRNA", linewidth=2.5, alpha=0.8)
    axes[1].plot(time_min, E_available, color=colors['e_available'], 
                 label="RNAP available (E)", linewidth=2.5, alpha=0.8)
    axes[1].plot(time_min, timeseries["RNAP_total"], color=colors['rnap_total'], 
                 label="RNAP total", linewidth=2, linestyle='--', alpha=0.7)
    axes[1].set_ylabel("RNAP (molecules)", fontsize=13, fontweight='bold')
    axes[1].legend(loc='best', frameon=True, shadow=True, fontsize=11)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)
    
    # Holoenzyme distribution
    axes[2].stackplot(time_min, 
                      timeseries["E_free"], 
                      timeseries["E_sigma70"], 
                      timeseries["E_sigmaS"],
                      labels=["E free", "E·σ70", "E·σS"],
                      colors=[colors['e_free'], colors['e_sigma70'], colors['e_sigmas']],
                      alpha=0.7)
    axes[2].set_xlabel("Time (min)", fontsize=13, fontweight='bold')
    axes[2].set_ylabel("Holoenzyme (molecules)", fontsize=13, fontweight='bold')
    axes[2].legend(loc='upper right', frameon=True, shadow=True, fontsize=11)
    axes[2].spines['top'].set_visible(False)
    axes[2].spines['right'].set_visible(False)
    
    plt.tight_layout()
    fig.savefig(out_path / "rnap_dynamics.png", dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path / 'rnap_dynamics.png'}")
    
    # Figure 2: Fractions and response
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Holoenzyme fractions
    axes[0].plot(time_min, timeseries["f_sigma70"], color=colors['f_sigma70'], 
                 label="f(σ70)", linewidth=3, alpha=0.8)
    axes[0].plot(time_min, timeseries["f_sigmaS"], color=colors['f_sigmas'], 
                 label="f(σS)", linewidth=3, alpha=0.8)
    axes[0].fill_between(time_min, timeseries["f_sigma70"], alpha=0.15, color=colors['f_sigma70'])
    axes[0].fill_between(time_min, timeseries["f_sigmaS"], alpha=0.15, color=colors['f_sigmas'])
    axes[0].set_ylabel("Holoenzyme Fraction", fontsize=13, fontweight='bold')
    axes[0].set_title("Sigma Factor Competition", fontsize=15, fontweight='bold', pad=15)
    axes[0].legend(loc='best', frameon=True, shadow=True, fontsize=12)
    axes[0].set_ylim([0, 1])
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)
    
    # Response factor
    axes[1].plot(time_min, timeseries["response_sigmaS"], color='#06A77D', 
                 linewidth=3, alpha=0.8)
    axes[1].axhline(y=1.0, color='#6C757D', linestyle='--', linewidth=2, 
                    alpha=0.6, label="Baseline (R=1)")
    axes[1].fill_between(time_min, timeseries["response_sigmaS"], 1.0, 
                         where=(timeseries["response_sigmaS"] >= 1.0),
                         alpha=0.2, color='#06A77D', label='Enhanced response')
    axes[1].fill_between(time_min, timeseries["response_sigmaS"], 1.0, 
                         where=(timeseries["response_sigmaS"] < 1.0),
                         alpha=0.2, color='#D62828', label='Reduced response')
    axes[1].set_xlabel("Time (min)", fontsize=13, fontweight='bold')
    axes[1].set_ylabel("Response Factor (R)", fontsize=13, fontweight='bold')
    axes[1].legend(loc='best', frameon=True, shadow=True, fontsize=11)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)
    
    plt.tight_layout()
    fig.savefig(out_path / "sigma_competition.png", dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path / 'sigma_competition.png'}")
    
    # Figure 3: Phase plot - E·σS vs E available (improved)
    fig, ax = plt.subplots(figsize=(10, 7))
    
    E_avail = timeseries["RNAP_total"] - timeseries["RNAP_rRNA"]
    mask = ~(np.isnan(E_avail) | np.isnan(timeseries["E_sigmaS"]))
    if np.sum(mask) > 0:
        scatter = ax.scatter(E_avail[mask], timeseries["E_sigmaS"][mask], 
                            c=time_min[mask], cmap='plasma', s=50, 
                            alpha=0.7, edgecolors='white', linewidth=0.5)
        
        # Add arrow to show direction
        if len(E_avail[mask]) > 10:
            step = len(E_avail[mask]) // 5
            for i in range(0, len(E_avail[mask])-step, step):
                ax.annotate('', xy=(E_avail[mask][i+step], timeseries["E_sigmaS"][mask][i+step]),
                           xytext=(E_avail[mask][i], timeseries["E_sigmaS"][mask][i]),
                           arrowprops=dict(arrowstyle='->', color='gray', lw=1.5, alpha=0.5))
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Time (min)', fontsize=12, fontweight='bold')
    
    ax.set_xlabel("E available (molecules)", fontsize=13, fontweight='bold')
    ax.set_ylabel("E·σS (molecules)", fontsize=13, fontweight='bold')
    ax.set_title("Phase Space: σS Holoenzyme Trajectory", fontsize=15, fontweight='bold', pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    fig.savefig(out_path / "phase_plot.png", dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path / 'phase_plot.png'}")
    
    plt.show()


# -------------------- Figure 6 (Mauri & Klumpp) utilities --------------------

def _sigmoid(x, k, theta):
    return 1.0 / (1.0 + np.exp(-k * (x - theta)))


def _sigma_pools_from_ppGpp(pp, p):
    # σS rises with ppGpp; σ70 slightly decreases
    fracS = _sigmoid(pp, p["k_sS"], p["theta_sS"])
    sigmaS = p["sigmaS_low"] + (p["sigmaS_high"] - p["sigmaS_low"]) * fracS

    frac70 = _sigmoid(pp, p["k_s70"], p["theta_s70"])
    sigma70 = p["sigma70_base"] * (1.0 - p["sigma70_drop"] * frac70)
    return float(sigma70), float(sigmaS)


def _make_composite_for_pp(pp, params=None, initial_state_override=None):
    proc = StringentResponseProcess(params or {})
    processes = {"sr": proc}
    topology = {"sr": {"bulk": ("bulk",), "sigma_state": ("sigma_state",), "rnap_state": ("rnap_state",)}}

    sigma70, sigmaS = _sigma_pools_from_ppGpp(pp, proc.parameters)
    state = {
        "bulk": {"ppGpp": float(pp)},
        "sigma_state": {"sigma70": sigma70, "sigmaS": sigmaS},
        "rnap_state": {},
    }
    if initial_state_override:
        for k, v in initial_state_override.items():
            if isinstance(state.get(k), dict) and isinstance(v, dict):
                state[k].update(v)
            else:
                state[k] = v

    return Composite({"processes": processes, "topology": topology, "state": state}), proc.parameters


def _run_settle(pp, settle_time=3.0, params=None):
    comp, p = _make_composite_for_pp(pp, params=params)
    sim = Engine(composite=comp)
    sim.update(settle_time)
    data = sim.emitter.get_timeseries()

    t = np.asarray(data["time"], dtype=float)
    def seq(store, key):
        s = data[store]
        return np.asarray([s[key][i] for i in range(len(t))], dtype=float)

    # Tail means as quasi-steady values
    w = max(1, int(0.2 * len(t)))
    def tail_mean(a):
        return float(np.nanmean(a[-w:] if len(a) else a))

    RNAP_total = tail_mean(seq("rnap_state", "RNAP_total"))
    RNAP_rRNA = tail_mean(seq("rnap_state", "RNAP_rRNA"))
    E = max(0.0, RNAP_total - RNAP_rRNA)
    E70 = tail_mean(seq("rnap_state", "E_sigma70"))
    ES = tail_mean(seq("rnap_state", "E_sigmaS"))
    return E, E70, ES, p


def _response_ln(E_vals, ES_vals):
    E = np.asarray(E_vals); ES = np.asarray(ES_vals)
    mask = (E > 0) & (ES > 0)
    E, ES = E[mask], ES[mask]
    if E.size < 2:
        return E, np.ones_like(E)
    lx, ly = np.log(E), np.log(ES)
    R = np.zeros_like(lx)
    if lx.size >= 3:
        R[1:-1] = (ly[2:] - ly[:-2]) / (lx[2:] - lx[:-2])
        R[0] = (ly[1] - ly[0]) / (lx[1] - lx[0])
        R[-1] = (ly[-1] - ly[-2]) / (lx[-1] - lx[-2])
    else:
        R[:] = (ly[-1] - ly[0]) / (lx[-1] - lx[0])
    return E, R


def make_fig6_like(params=None, outdir="out/stringent_response/fig6", pp_min=0.0, pp_max=3.0, n_pp=140, settle_time=4.0):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)

    # Sweep ppGpp → collect E, E·σ70, E·σS
    levels = np.linspace(pp_min, pp_max, n_pp)
    E_vals, E70_vals, ES_vals = [], [], []
    last_p = None
    for pp in levels:
        E, E70, ES, last_p = _run_settle(pp, settle_time=settle_time, params=params)
        E_vals.append(E); E70_vals.append(E70); ES_vals.append(ES)

    # Sort by E (x-axis)
    order = np.argsort(E_vals)
    E_sorted = np.asarray(E_vals)[order]
    E70_sorted = np.asarray(E70_vals)[order]
    ES_sorted = np.asarray(ES_vals)[order]

    # Panel B
    pdef = StringentResponseProcess.defaults if params is None else {**StringentResponseProcess.defaults, **(params or {})}
    Eg = float(pdef.get("E_growth_ref", 10000.0))
    Es = float(pdef.get("E_stress_ref", 8000.0))
    figB, axB = plt.subplots(figsize=(6.8, 4.4))
    axB.plot(E_sorted, E70_sorted, label="E·σ70", color="tab:blue", lw=2)
    axB.plot(E_sorted, ES_sorted, label="E·σAlt (σS)", color="tab:green", lw=2)
    axB.axvline(Eg, ls="--", color="k", alpha=0.8)
    axB.axvline(Es, ls=":", color="k", alpha=0.8)
    axB.set_xlabel("E (available RNAP)")
    axB.set_ylabel("Holoenzyme (molecules)")
    axB.set_title("B: E·σ vs E")
    axB.legend(loc="best")
    figB.tight_layout(); figB.savefig(out / "fig6_panel_B.png", dpi=180); plt.close(figB)

    # Panel C: Response factor
    Ex, R = _response_ln(E_sorted, ES_sorted)
    figC, axC = plt.subplots(figsize=(6.8, 4.4))
    lo, hi = (Es, Eg) if Es < Eg else (Eg, Es)
    axC.axvspan(lo, hi, color="0.92")
    axC.plot(Ex, R, color="tab:green", lw=2)
    axC.axvline(Eg, ls="--", color="k", alpha=0.8)
    axC.axvline(Es, ls=":", color="k", alpha=0.8)
    axC.set_xlabel("E (available RNAP)")
    axC.set_ylabel("Response factor R")
    axC.set_title("C: Response vs E")
    figC.tight_layout(); figC.savefig(out / "fig6_panel_C.png", dpi=180); plt.close(figC)

    # Panels D/E heatmaps on (E, σS)
    # Build an E axis via pp sweep and record σS path
    points_E = 70; points_sigmaS = 70
    pp_levels = np.linspace(pp_min, pp_max, points_E)
    E_axis = np.zeros(points_E); sS_path = np.zeros(points_E)
    for j, pp in enumerate(pp_levels):
        comp, p = _make_composite_for_pp(pp, params=params)
        sim = Engine(composite=comp); sim.update(3.0)
        data = sim.emitter.get_timeseries()
        t = np.asarray(data["time"], dtype=float)
        w = max(1, int(0.2 * len(t)))
        def tail_mean(a): return float(np.nanmean(a[-w:]))
        RNAP_total = tail_mean([data["rnap_state"]["RNAP_total"][i] for i in range(len(t))])
        RNAP_rRNA = tail_mean([data["rnap_state"]["RNAP_rRNA"][i] for i in range(len(t))])
        E_axis[j] = max(0.0, RNAP_total - RNAP_rRNA)
        sS_path[j] = float(data["sigma_state"]["sigmaS"][-1])

    order = np.argsort(E_axis)
    E_axis = E_axis[order]; sS_path = sS_path[order]

    sigmaS_vals = np.linspace(p["sigmaS_low"], p["sigmaS_high"], points_sigmaS)
    sigma70_const = float(p["sigma70_base"])
    Kd70 = float(p["Kd_sigma70"]); KdS = float(p["Kd_sigmaS"])

    # D: E·σS(E, σS) via equilibrium allocation
    Z_Es = np.zeros((points_sigmaS, points_E))
    for j, E in enumerate(E_axis):
        denom = 1.0 + (sigma70_const / Kd70) + (sigmaS_vals / KdS)
        E_free = E / denom
        Z_Es[:, j] = E_free * (sigmaS_vals / KdS)

    figD, axD = plt.subplots(figsize=(7.0, 5.0))
    imD = axD.imshow(
        Z_Es, origin="lower", aspect="auto",
        extent=[E_axis[0], E_axis[-1], sigmaS_vals[0], sigmaS_vals[-1]],
        cmap="gray_r",
    )
    axD.plot(E_axis, sS_path, "w--", lw=1.6, alpha=0.95)
    axD.set_xlabel("E (available RNAP)")
    axD.set_ylabel("σAlt (σS)")
    axD.set_title("D: E·σAlt heatmap")
    cbD = plt.colorbar(imD, ax=axD, pad=0.01); cbD.set_label("E·σS")
    figD.tight_layout(); figD.savefig(out / "fig6_panel_D.png", dpi=180); plt.close(figD)

    # E: response ridge R along the stress path
    ES_path = []
    for e, sS in zip(E_axis, sS_path):
        denom = 1.0 + (sigma70_const / Kd70) + (sS / KdS)
        E_free = e / denom
        ES_path.append(E_free * (sS / KdS))
    ES_path = np.asarray(ES_path)
    Ex, R_path = _response_ln(E_axis, ES_path)

    Z_R = np.full_like(Z_Es, np.nan, dtype=float)
    for j, Ecol in enumerate(E_axis):
        k = int(np.argmin(np.abs(Ex - Ecol)))
        sS_target = sS_path[k]
        i = int(np.argmin(np.abs(sigmaS_vals - sS_target)))
        Z_R[i, j] = R_path[k]

    figE, axE = plt.subplots(figsize=(7.0, 5.0))
    imE = axE.imshow(
        Z_R, origin="lower", aspect="auto",
        extent=[E_axis[0], E_axis[-1], sigmaS_vals[0], sigmaS_vals[-1]],
        cmap="gray_r",
        vmin=np.nanmin(R_path), vmax=np.nanmax(R_path),
    )
    axE.plot(E_axis, sS_path, "w--", lw=1.6, alpha=0.95)
    axE.set_xlabel("E (available RNAP)")
    axE.set_ylabel("σAlt (σS)")
    axE.set_title("E: Response ridge")
    cbE = plt.colorbar(imE, ax=axE, pad=0.01); cbE.set_label("R = d ln(E·σS) / d ln(E)")
    figE.tight_layout(); figE.savefig(out / "fig6_panel_E.png", dpi=180); plt.close(figE)

    return {
        "panel_B": str(out / "fig6_panel_B.png"),
        "panel_C": str(out / "fig6_panel_C.png"),
        "panel_D": str(out / "fig6_panel_D.png"),
        "panel_E": str(out / "fig6_panel_E.png"),
    }


def main():
    """
    Main function to run simulations with different scenarios.
    """
    print("Running Stringent Response Simulations with odeint...")
    print("=" * 60)
    
    # Scenario 1: Step increase in ppGpp (growth to stress transition)
    print("\nScenario 1: Step increase in ppGpp (growth → stress)")
    ppgpp_timeline = [
        (0.0, 0.1),    # Low ppGpp (growth)
        (50.0, 2.5),   # High ppGpp (stress)
    ]
    
    data = run_stringent_response_simulation(
        total_time=100.0,
        ppgpp_timeline=ppgpp_timeline,
    )
    
    timeseries = extract_timeseries(data)
    if timeseries is not None:
        plot_stringent_response(timeseries, out_dir="out/stringent_response/step_increase")
    
    # Scenario 2: Gradual increase in ppGpp
    print("\nScenario 2: Gradual increase in ppGpp")
    ppgpp_timeline = [
        (0.0, 0.1),
        (20.0, 0.5),
        (40.0, 1.0),
        (60.0, 1.5),
        (80.0, 2.0),
    ]
    
    data = run_stringent_response_simulation(
        total_time=100.0,
        ppgpp_timeline=ppgpp_timeline,
    )
    
    timeseries = extract_timeseries(data)
    if timeseries is not None:
        plot_stringent_response(timeseries, out_dir="out/stringent_response/gradual_increase")
    
    # Scenario 3: Oscillating ppGpp
    print("\nScenario 3: Oscillating ppGpp")
    ppgpp_timeline = [
        (0.0, 0.1),
        (25.0, 2.0),
        (50.0, 0.1),
        (75.0, 2.0),
    ]
    
    data = run_stringent_response_simulation(
        total_time=100.0,
        ppgpp_timeline=ppgpp_timeline,
    )
    
    timeseries = extract_timeseries(data)
    if timeseries is not None:
        plot_stringent_response(timeseries, out_dir="out/stringent_response/oscillating")

    # Build Figure 6-like panels
    print("\nBuilding Figure 6-like panels (B–E) ...")
    paths = make_fig6_like()
    for k, v in paths.items():
        print(f"Saved {k}: {v}")
    
    print("\n" + "=" * 60)
    print("All simulations completed successfully!")
    print("Check the 'out/stringent_response/' directory for plots.")


if __name__ == "__main__":
    main()