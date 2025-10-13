"""
RNAP sigma competition: analysis and plotting

This script analyzes the RNAP_Sigma_Allocator process and produces:
1) Timeseries: f_sigma fractions and RNAP allocations at a chosen nutrient level
2) Nutrient dose–response: steady f_sigmaS vs constant GLC
3) Sigma ratio map: steady f_sigmaS vs RpoS/RpoD pool ratio
4) Competitor sensitivity: effect of a generic competitor pool on E_free and fractions

Outputs are saved to: out/processes/rnap/*.png
"""

import matplotlib

matplotlib.use("Agg")  # headless-friendly backend
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from vivarium.core.composer import Composite
from vivarium.core.engine import Engine

from rnap_sigma_allocator import RNAP_Sigma_Allocator


def _create_composite(initial_state=None, params=None):
    proc = RNAP_Sigma_Allocator(params or {})

    processes = {"alloc": proc}
    topology = {
        "alloc": {
            "bulk": ("bulk",),
            "environment": ("environment",),
            "competitors": ("competitors",),
            "rnap": ("rnap",),
            "transcription": ("transcription",),
        }
    }
    state = {
        "bulk": {"RpoD": 1000.0, "RpoS": 100.0},
        "environment": {"GLC": 1.0},
        "competitors": {},  # add pools here if params["competitor_Kd"] is set
        "rnap": {},
        "transcription": {},
    }
    # shallow-merge overrides
    if initial_state:
        for k, v in initial_state.items():
            if isinstance(state.get(k), dict) and isinstance(v, dict):
                state[k].update(v)
            else:
                state[k] = v

    return Composite({"processes": processes, "topology": topology, "state": state})


def _run(total_time=300, initial_state=None, params=None):
    comp = _create_composite(initial_state=initial_state, params=params)
    sim = Engine(composite=comp)
    sim.update(total_time)
    data = sim.emitter.get_timeseries()

    t = np.asarray(data["time"], dtype=float)

    def seq(store, key, default=0.0):
        if key not in store:
            return np.full_like(t, fill_value=default, dtype=float)
        return np.asarray([store[key][i] for i in range(len(t))], dtype=float)

    rnap = data["rnap"]
    tx = data["transcription"]
    env = data["environment"]

    return {
        "t": t,
        "GLC": seq(env, "GLC"),
        "E_free": seq(rnap, "E_free"),
        "E_sigma70": seq(rnap, "E_sigma70"),
        "E_sigmaS": seq(rnap, "E_sigmaS"),
        "f_sigma70": seq(tx, "f_sigma70"),
        "f_sigmaS": seq(tx, "f_sigmaS"),
    }


def plot_timeseries(
    glc=0.5, total_time=300, out_path="out/processes/rnap/timeseries.png"
):
    series = _run(total_time=total_time, initial_state={"environment": {"GLC": glc}})
    t = series["t"]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(3, 1, figsize=(7, 8), sharex=True)

    # Nutrient
    axs[0].plot(t, series["GLC"], color="tab:green")
    axs[0].set_ylabel("GLC")

    # Fractions
    axs[1].plot(t, series["f_sigma70"], label="f_sigma70", color="tab:blue")
    axs[1].plot(t, series["f_sigmaS"], label="f_sigmaS", color="tab:orange")
    axs[1].set_ylabel("fractions")
    axs[1].legend(loc="best")

    # Allocations
    axs[2].plot(t, series["E_free"], label="E_free", color="k")
    axs[2].plot(t, series["E_sigma70"], label="E·σ70", color="tab:blue")
    axs[2].plot(t, series["E_sigmaS"], label="E·σS", color="tab:orange")
    axs[2].set_ylabel("allocations")
    axs[2].set_xlabel("time (s)")
    axs[2].legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_dose_response(
    n_points=21,
    total_time=600,
    alpha_affinity=None,
    out_path="out/processes/rnap/dose_response.png",
):
    alpha_affinity = alpha_affinity or {"RpoD": 0.0, "RpoS": 2.0}
    levels = np.linspace(0.0, 1.0, n_points)
    fS_ss, f70_ss = [], []
    for lvl in levels:
        s = _run(
            total_time=total_time,
            initial_state={"environment": {"GLC": float(lvl)}},
            params={"alpha_affinity": alpha_affinity},
        )
        w = max(1, int(0.1 * s["t"].size))
        fS_ss.append(s["f_sigmaS"][-w:].mean())
        f70_ss.append(s["f_sigma70"][-w:].mean())

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(6.0, 4.0))
    ax.plot(levels, fS_ss, marker="o", label="f_sigmaS (steady)", color="tab:orange")
    ax.plot(levels, f70_ss, marker="s", label="f_sigma70 (steady)", color="tab:blue")
    ax.set_xlabel("GLC (constant)")
    ax.set_ylabel("fraction")
    ax.set_title("RNAP allocation vs nutrient level")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_sigma_ratio_map(
    glc=0.2,
    RpoS_range=(10.0, 2000.0),
    RpoD_range=(200.0, 5000.0),
    points=30,
    total_time=600,
    out_path="out/processes/rnap/sigma_ratio_map.png",
):
    # Map steady f_sigmaS across RpoS and RpoD pools
    RpoS_vals = np.linspace(RpoS_range[0], RpoS_range[1], points)
    RpoD_vals = np.linspace(RpoD_range[0], RpoD_range[1], points)

    Z = np.zeros((points, points))
    for i, s_pool in enumerate(RpoS_vals):
        for j, d_pool in enumerate(RpoD_vals):
            series = _run(
                total_time=total_time,
                initial_state={
                    "environment": {"GLC": glc},
                    "bulk": {"RpoS": float(s_pool), "RpoD": float(d_pool)},
                },
            )
            w = max(1, int(0.1 * series["t"].size))
            Z[i, j] = series["f_sigmaS"][-w:].mean()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(6.5, 5.0))
    im = ax.imshow(
        Z,
        origin="lower",
        aspect="auto",
        extent=[RpoD_vals[0], RpoD_vals[-1], RpoS_vals[0], RpoS_vals[-1]],
        cmap="viridis",
    )
    ax.set_xlabel("RpoD pool")
    ax.set_ylabel("RpoS pool")
    cb = plt.colorbar(im, ax=ax)
    cb.set_label("steady f_sigmaS")
    ax.set_title(f"Sigma ratio map (GLC={glc})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_competitor_sensitivity(
    glc=0.5,
    comp_id="DNA_ns",
    Kd_comp=1.0,
    comp_min=0.0,
    comp_max=2e5,
    points=20,
    total_time=300,
    out_path="out/processes/rnap/competitor_sensitivity.png",
):
    # Sweep competitor pool while keeping Kd fixed, observe E_free and fractions
    pools = np.linspace(comp_min, comp_max, points)
    E_free_tail, fS_tail, f70_tail = [], [], []

    for pool in pools:
        series = _run(
            total_time=total_time,
            initial_state={
                "environment": {"GLC": glc},
                "competitors": {comp_id: float(pool)},
            },
            params={"competitor_Kd": {comp_id: float(Kd_comp)}},
        )
        w = max(1, int(0.1 * series["t"].size))
        E_free_tail.append(series["E_free"][-w:].mean())
        fS_tail.append(series["f_sigmaS"][-w:].mean())
        f70_tail.append(series["f_sigma70"][-w:].mean())

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax1 = plt.subplots(1, 1, figsize=(6.8, 4.2))
    ax1.plot(pools, E_free_tail, color="k", label="E_free (steady)")
    ax1.set_xlabel(f"{comp_id} pool")
    ax1.set_ylabel("E_free", color="k")
    ax1.tick_params(axis="y", labelcolor="k")

    ax2 = ax1.twinx()
    ax2.plot(pools, fS_tail, color="tab:orange", label="f_sigmaS (steady)")
    ax2.plot(pools, f70_tail, color="tab:blue", label="f_sigma70 (steady)")
    ax2.set_ylabel("fraction")
    ax2.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main():
    base = Path("out/processes/rnap")
    base.mkdir(parents=True, exist_ok=True)

    # 1) Timeseries at a chosen nutrient level
    plot_timeseries(glc=0.5, total_time=300, out_path=base / "timeseries.png")

    # 2) Nutrient dose–response with stress-favoring σS
    plot_dose_response(n_points=21, total_time=600, out_path=base / "dose_response.png")

    # 3) Sigma ratio map
    plot_sigma_ratio_map(glc=0.2, total_time=600, out_path=base / "sigma_ratio_map.png")

    # 4) Competitor sensitivity (optional competitor example)
    plot_competitor_sensitivity(
        glc=0.5,
        comp_id="DNA_ns",
        Kd_comp=1.0,
        comp_min=0.0,
        comp_max=2e5,
        points=24,
        total_time=300,
        out_path=base / "competitor_sensitivity.png",
    )

    print(f"Saved plots to: {base.resolve()}")


if __name__ == "__main__":
    main()
