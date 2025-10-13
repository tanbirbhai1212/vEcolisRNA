import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from vivarium.core.composer import Composite
from vivarium.core.engine import Engine

from rpos_lifecycle import RpoS_Lifecycle


def create_composite(initial_state=None, params=None):
    proc = RpoS_Lifecycle(params or {})

    processes = {"rpos": proc}
    topology = {
        "rpos": {
            "bulk": ("bulk",),
            "regulators": ("regulators",),
            "environment": ("environment",),
        }
    }
    default_state = {
        "bulk": {"RpoS": 100.0, "rpoS_mRNA": 0.0, "Hfq": 200.0},
        "regulators": {
            "ArcZ_sRNA": 1.0,
            "DsrA_sRNA": 0.0,
            "RprA_sRNA": 0.0,
            "OxyS_sRNA": 0.0,
            "CyaR_sRNA": 0.0,
        },
        "environment": {"GLC": 1.0},
    }
    if initial_state:
        # shallow-merge user initial_state into default_state
        for k, v in initial_state.items():
            default_state.setdefault(k, {}).update(v)

    return Composite(
        {"processes": processes, "topology": topology, "state": default_state}
    )


def run_sim(total_time=600, initial_state=None, params=None):
    comp = create_composite(initial_state=initial_state, params=params)
    sim = Engine(composite=comp)
    sim.update(total_time)
    data = sim.emitter.get_timeseries()
    t = np.asarray(data["time"], dtype=float)

    def seq(store, key):
        return np.asarray([store[key][i] for i in range(len(t))], dtype=float)

    bulk = data["bulk"]
    env = data["environment"]
    regs = data.get("regulators", {})

    series = {
        "t": t,
        "RpoS": seq(bulk, "RpoS"),
        "mRNA": seq(bulk, "rpoS_mRNA"),
        "GLC": seq(env, "GLC") if "GLC" in env else np.zeros_like(t),
        "Hfq": seq(bulk, "Hfq") if "Hfq" in bulk else np.zeros_like(t),
        "ArcZ": seq(regs, "ArcZ_sRNA") if "ArcZ_sRNA" in regs else np.zeros_like(t),
        "DsrA": seq(regs, "DsrA_sRNA") if "DsrA_sRNA" in regs else np.zeros_like(t),
        "RprA": seq(regs, "RprA_sRNA") if "RprA_sRNA" in regs else np.zeros_like(t),
        "OxyS": seq(regs, "OxyS_sRNA") if "OxyS_sRNA" in regs else np.zeros_like(t),
        "CyaR": seq(regs, "CyaR_sRNA") if "CyaR_sRNA" in regs else np.zeros_like(t),
    }

    # reconstruct translation gate = 1(Hfq>0) * max(activators) * (1 - max(repressors))
    hfq_ok = (series["Hfq"] > 0).astype(float)
    has_act = np.maximum.reduce([series["ArcZ"], series["DsrA"], series["RprA"]])
    no_rep = 1.0 - np.maximum(series["OxyS"], series["CyaR"])
    series["gate"] = hfq_ok * has_act * np.clip(no_rep, 0.0, 1.0)
    return series


def plot_gate_timeseries(series, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = series["t"]

    fig, axs = plt.subplots(4, 1, figsize=(7, 9), sharex=True)
    axs[0].plot(t, series["GLC"])
    axs[0].set_ylabel("GLC")

    axs[1].plot(t, series["gate"], color="purple")
    axs[1].set_ylabel("gate")

    axs[2].plot(t, series["mRNA"], color="tab:orange")
    axs[2].set_ylabel("rpoS mRNA")
    axs[3].plot(t, series["RpoS"], color="tab:blue")
    axs[3].set_ylabel("RpoS")
    axs[3].set_xlabel("time (s)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_phase_plane(series, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = series["t"]
    m = series["mRNA"]
    p = series["RpoS"]

    # color by time
    cmap = plt.get_cmap("viridis")
    colors = (t - t.min()) / (t.max() - t.min() + 1e-12)

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    sc = ax.scatter(m, p, c=colors, cmap=cmap, s=12)
    ax.plot(m, p, alpha=0.3, color="gray", linewidth=1)
    ax.set_xlabel("rpoS mRNA")
    ax.set_ylabel("RpoS")
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label("relative time")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_dose_response(
    n_points=15, total_time=1200, out_path="out/processes/rpos/dose_response.png"
):
    levels = np.linspace(0.0, 1.0, n_points)
    steady = []
    for lvl in levels:
        series = run_sim(
            total_time=total_time, initial_state={"environment": {"GLC": lvl}}
        )
        # take last 10% window mean as steady-state estimate
        w = max(1, int(0.1 * series["t"].size))
        steady.append(series["RpoS"][-w:].mean())

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    ax.plot(levels, steady, marker="o")
    ax.set_xlabel("GLC (constant)")
    ax.set_ylabel("steady RpoS (mean of tail)")
    ax.set_title("RpoS nutrient dose–response")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sweep_heatmap(
    ss_vals=(1.5, 4.0),
    tx_vals=(1.0, 4.0),
    grid=12,
    total_time=1200,
    out_path="out/processes/rpos/heatmap.png",
):
    stress_sensitivity = np.linspace(ss_vals[0], ss_vals[1], grid)
    tx_stress_fold = np.linspace(tx_vals[0], tx_vals[1], grid)

    Z = np.zeros((grid, grid))
    for i, ss in enumerate(stress_sensitivity):
        for j, tx in enumerate(tx_stress_fold):
            series = run_sim(
                total_time=total_time,
                params={
                    "stress_sensitivity": float(ss),
                    "tx_stress_fold": float(tx),
                },
            )
            w = max(1, int(0.1 * series["t"].size))
            Z[i, j] = series["RpoS"][-w:].mean()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    im = ax.imshow(
        Z,
        origin="lower",
        aspect="auto",
        extent=[tx_vals[0], tx_vals[1], ss_vals[0], ss_vals[1]],
        cmap="magma",
    )
    ax.set_xlabel("tx_stress_fold")
    ax.set_ylabel("stress_sensitivity")
    cb = plt.colorbar(im, ax=ax)
    cb.set_label("steady RpoS (mean of tail)")
    ax.set_title("RpoS sensitivity sweep")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_srna_pulse(total_time=600, out_path="out/processes/rpos/srna_pulse.png"):
    # Two phases: activators on early, repressors on late
    # We approximate by running two sims back-to-back, continuing from the end state.
    # Phase 1: activators on, repressors off
    series1 = run_sim(
        total_time=total_time // 2,
        initial_state={
            "regulators": {
                "ArcZ_sRNA": 1.0,
                "DsrA_sRNA": 0.0,
                "RprA_sRNA": 0.0,
                "OxyS_sRNA": 0.0,
                "CyaR_sRNA": 0.0,
            }
        },
    )
    # Phase 2: activators off, repressors on (start from last values)
    init2 = {
        "bulk": {
            "RpoS": series1["RpoS"][-1],
            "rpoS_mRNA": series1["mRNA"][-1],
            "Hfq": series1["Hfq"][-1],
        },
        "regulators": {
            "ArcZ_sRNA": 0.0,
            "DsrA_sRNA": 0.0,
            "RprA_sRNA": 0.0,
            "OxyS_sRNA": 1.0,
            "CyaR_sRNA": 1.0,
        },
        "environment": {"GLC": series1["GLC"][-1]},
    }
    series2 = run_sim(total_time=total_time // 2, initial_state=init2)

    # stitch
    t = np.concatenate([series1["t"], series2["t"] + series1["t"][-1]])
    gate = np.concatenate([series1["gate"], series2["gate"]])
    mRNA = np.concatenate([series1["mRNA"], series2["mRNA"]])
    RpoS = np.concatenate([series1["RpoS"], series2["RpoS"]])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    axs[0].plot(t, gate, color="purple")
    axs[0].set_ylabel("gate")
    axs[1].plot(t, mRNA, color="tab:orange")
    axs[1].set_ylabel("rpoS mRNA")
    axs[2].plot(t, RpoS, color="tab:blue")
    axs[2].set_ylabel("RpoS")
    axs[2].set_xlabel("time (s)")
    axs[0].axvline(
        t[len(series1["t"]) - 1],
        color="k",
        linestyle="--",
        alpha=0.5,
        label="pulse switch",
    )
    axs[0].legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    base = Path("out/processes/rpos")
    base.mkdir(parents=True, exist_ok=True)

    # 1) Gate timeseries
    series = run_sim(total_time=600)
    plot_gate_timeseries(series, base / "gate_timeseries.png")

    # 2) Phase plane (mRNA vs RpoS)
    plot_phase_plane(series, base / "phase_plane.png")

    # 3) Dose–response over constant GLC
    plot_dose_response(out_path=base / "dose_response.png")

    # 4) Parameter sweep heatmap (steady-state RpoS)
    plot_sweep_heatmap(out_path=base / "heatmap.png")

    # 5) sRNA pulse experiment
    plot_srna_pulse(out_path=base / "srna_pulse.png")

    print("Saved plots in:", base.resolve())


if __name__ == "__main__":
    main()
