"""
Run and plot the stringent response simulation matching Figure 6 style
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from vivarium.core.composer import Composite
from vivarium.core.engine import Engine

from stringent_responseses_process import StringentResponseProcess


def run_stringent_response_simulation(
        total_time=100.0,
        ppgpp_timeline=None,
        params=None,
):
    proc_params = params or {}
    if 'time_step' not in proc_params:
        proc_params['time_step'] = 0.05

    proc = StringentResponseProcess(proc_params)

    processes = {"stringent_response": proc}
    topology = {
        "stringent_response": {
            "bulk": ("bulk",),
            "sigma_state": ("sigma_state",),
            "rnap_state": ("rnap_state",),
        }
    }

    # --- initial ppGpp and sigma pools ---
    pp0 = 0.1 if ppgpp_timeline is None else float(ppgpp_timeline[0][1])
    # Use the process' own mapping to get σ pools consistent with its params
    try:
        sigma70_0, sigmaS_0 = proc._sigma_from_ppgpp(pp0)
    except AttributeError:
        # Fallback if the helper isn't available
        sigma70_0 = proc.parameters.get("sigma70_init",
                         proc.parameters.get("sigma70_base", 6000.0))
        sigmaS_0  = proc.parameters.get("sigmaS_init",
                         proc.parameters.get("sigmaS_low", 800.0))

    initial_state = {
        "bulk": {"ppGpp": pp0},
        "sigma_state": {
            "sigma70": float(sigma70_0),
            "sigmaS":  float(sigmaS_0),
        },
        "rnap_state": {
            "RNAP_total": float(proc.parameters["RNAP_total"]),
            "E_free": 0.0,
            "E_sigma70": 0.0,
            "E_sigmaS": 0.0,
            # start with growth allocation unless your process computes this each step
            "RNAP_rRNA": float(proc.parameters.get("RNAP_rRNA_growth", 4000.0)),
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

    emitter_cfg = {"type": "timeseries"}
    sim = Engine(composite=composite, emitter=emitter_cfg)
    sim.update(1e-6)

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
    time = np.array(data.get("time", []))
    if time.size == 0:
        return None

    result = {"time": time}

    def series_for(path_tuple=None, store_name=None, key_name=None):
        n = len(time)
        if path_tuple is not None and path_tuple in data:
            arr = np.asarray(data[path_tuple])
            return arr if arr.size == n else np.full(n, np.nan)

        store = data.get(store_name, None)
        if isinstance(store, dict):
            if key_name in store and isinstance(store[key_name], (list, tuple, np.ndarray)):
                arr = np.asarray(store[key_name])
                return arr if arr.size == n else np.full(n, np.nan)

            values = []
            for t in time:
                val = store.get(t, None)
                if isinstance(val, dict):
                    values.append(val.get(key_name, np.nan))
                else:
                    values.append(np.nan)
            return np.asarray(values)

        return np.full(n, np.nan)

    result["ppGpp"] = series_for(("bulk", "ppGpp"), "bulk", "ppGpp")
    result["sigma70_total"] = series_for(("sigma_state", "sigma70"), "sigma_state", "sigma70")
    result["sigmaS_total"] = series_for(("sigma_state", "sigmaS"), "sigma_state", "sigmaS")

    for key in ["E_free", "E_sigma70", "E_sigmaS", "E_available", "f_sigma70", "f_sigmaS", "response_sigmaS", "RNAP_total", "RNAP_rRNA"]:
        result[key] = series_for(("rnap_state", key), "rnap_state", key)

    return result


def plot_figure6_style(timeseries, out_dir="out/stringent_response"):
    """Create plots matching Figure 6 style from Mauri & Klumpp 2014."""
    if timeseries is None:
        return

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    time_min = timeseries["time"] / 60.0

    # Panel B-style: E·σ70 and E·σAlt vs E
    fig_b, ax_b = plt.subplots(figsize=(7, 5))

    E_avail = timeseries["E_available"]
    E_sigma70 = timeseries["E_sigma70"]
    E_sigmaS = timeseries["E_sigmaS"]

    mask = ~np.isnan(E_avail)
    ax_b.plot(E_avail[mask], E_sigma70[mask], 'b-', linewidth=3, label='E·σ70', alpha=0.8)
    ax_b.plot(E_avail[mask], E_sigmaS[mask], 'g-', linewidth=3, label='E·σAlt', alpha=0.8)

    # Mark growth and stress points
    E_g = 8000
    E_s = 6000
    ax_b.axvline(E_g, color='k', linestyle='--', alpha=0.5, linewidth=1.5)
    ax_b.axvline(E_s, color='k', linestyle=':', alpha=0.5, linewidth=1.5)
    ax_b.text(E_g, ax_b.get_ylim()[1] * 0.95, '$E_g$', ha='center', fontsize=12, fontweight='bold')
    ax_b.text(E_s, ax_b.get_ylim()[1] * 0.95, '$E_s$', ha='center', fontsize=12, fontweight='bold')

    ax_b.set_xlabel('E (available RNAP)', fontsize=13, fontweight='bold')
    ax_b.set_ylabel('Holoenzyme (molecules)', fontsize=13, fontweight='bold')
    ax_b.set_title('Panel B: Holoenzyme vs Available RNAP', fontsize=14, fontweight='bold')
    ax_b.legend(fontsize=12, frameon=True, shadow=True)
    ax_b.grid(True, alpha=0.3)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)

    fig_b.tight_layout()
    fig_b.savefig(out_path / "panel_B_style.png", dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path / 'panel_B_style.png'}")

    # Panel C-style: Response factor vs E
    fig_c, ax_c = plt.subplots(figsize=(7, 5))

    response = timeseries["response_sigmaS"]

    # Shaded region between E_s and E_g
    ax_c.axvspan(E_s, E_g, color='lightgray', alpha=0.3, label='Competition region')
    ax_c.plot(E_avail[mask], response[mask], 'g-', linewidth=3, alpha=0.8)
    ax_c.axvline(E_g, color='k', linestyle='--', alpha=0.5, linewidth=1.5)
    ax_c.axvline(E_s, color='k', linestyle=':', alpha=0.5, linewidth=1.5)
    ax_c.axhline(1.0, color='gray', linestyle='-', alpha=0.4, linewidth=1)

    ax_c.set_xlabel('E (available RNAP)', fontsize=13, fontweight='bold')
    ax_c.set_ylabel('Response factor R', fontsize=13, fontweight='bold')
    ax_c.set_title('Panel C: Response Factor', fontsize=14, fontweight='bold')
    ax_c.set_ylim([0, 3])
    ax_c.legend(fontsize=11, frameon=True, shadow=True)
    ax_c.grid(True, alpha=0.3)
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)

    fig_c.tight_layout()
    fig_c.savefig(out_path / "panel_C_style.png", dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path / 'panel_C_style.png'}")

    # Time series dynamics
    fig_time, axes = plt.subplots(4, 1, figsize=(12, 12))

    # ppGpp
    axes[0].plot(time_min, timeseries["ppGpp"], 'k-', linewidth=2.5, alpha=0.8)
    axes[0].fill_between(time_min, timeseries["ppGpp"], alpha=0.2, color='black')
    axes[0].set_ylabel("ppGpp (a.u.)", fontsize=12, fontweight='bold')
    axes[0].set_title("Stringent Response Dynamics", fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)

    # RNAP allocation
    E_rrna = timeseries.get("RNAP_rRNA", np.zeros_like(time_min))
    axes[1].plot(time_min, E_rrna, 'r-', label="RNAP on rRNA", linewidth=2.5)
    axes[1].plot(time_min, E_avail, 'b-', label="E available", linewidth=2.5)
    axes[1].plot(time_min, timeseries["RNAP_total"], 'k--', label="Total RNAP", linewidth=1.5, alpha=0.7)
    axes[1].set_ylabel("RNAP (molecules)", fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=11, frameon=True, shadow=True)
    axes[1].grid(True, alpha=0.3)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)

    # Holoenzyme distribution
    E_free = timeseries.get("E_free", np.zeros_like(time_min))
    axes[2].plot(time_min, E_sigma70, 'b-', label="E·σ70", linewidth=2.5, alpha=0.8)
    axes[2].plot(time_min, E_sigmaS, 'g-', label="E·σAlt", linewidth=2.5, alpha=0.8)
    axes[2].plot(time_min, E_free, 'gray', label="E free", linewidth=2, alpha=0.6)
    axes[2].set_ylabel("Holoenzyme (molecules)", fontsize=12, fontweight='bold')
    axes[2].legend(fontsize=11, frameon=True, shadow=True)
    axes[2].grid(True, alpha=0.3)
    axes[2].spines['top'].set_visible(False)
    axes[2].spines['right'].set_visible(False)

    # Response factor
    axes[3].plot(time_min, response, 'g-', linewidth=2.5, alpha=0.8)
    axes[3].axhline(1.0, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)
    axes[3].fill_between(time_min, response, 1.0, where=(response >= 1.0), alpha=0.2, color='green')
    axes[3].set_xlabel("Time (min)", fontsize=12, fontweight='bold')
    axes[3].set_ylabel("Response factor R", fontsize=12, fontweight='bold')
    axes[3].grid(True, alpha=0.3)
    axes[3].spines['top'].set_visible(False)
    axes[3].spines['right'].set_visible(False)

    fig_time.tight_layout()
    fig_time.savefig(out_path / "time_series_dynamics.png", dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path / 'time_series_dynamics.png'}")

    plt.show()


def main():
    print("Running Stringent Response Simulations (Figure 6 style)...")
    print("=" * 60)

    # Scenario 1: Growth to stress transition
    print("\nScenario 1: Growth → Stress transition")
    ppgpp_timeline = [
        (0.0, 0.1),
        (50.0, 2.5),
    ]

    data = run_stringent_response_simulation(
        total_time=100.0,
        ppgpp_timeline=ppgpp_timeline,
    )

    timeseries = extract_timeseries(data)
    if timeseries is not None:
        plot_figure6_style(timeseries, out_dir="out/stringent_response/fig6_style")

    print("\n" + "=" * 60)
    print("Simulation completed! Check 'out/stringent_response/fig6_style/' for plots.")


if __name__ == "__main__":
    main()