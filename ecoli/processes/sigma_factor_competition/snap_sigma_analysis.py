"""
RNAP sigma competition: analysis and plotting

This script analyzes the RNAP_Sigma_Allocator process and produces:
1) Timeseries: f_sigma fractions and RNAP allocations at a chosen nutrient level
2) Nutrient dose–response: steady f_sigmaS vs constant GLC
3) Sigma ratio map: steady f_sigmaS vs RpoS/RpoD pool ratio
4) Competitor sensitivity: effect of a generic competitor pool on E_free and fractions

Outputs are saved to: out/processes/rnap/*.png
"""

from pathlib import Path
import numpy as np

from vivarium.core.composer import Composite
from vivarium.core.engine import Engine

# We will not rely on vivarium's plot_variables because its signature
# does not support title/xlabel/ylabel in this environment.
# from vivarium.plots.simulation_output import plot_variables

# Keep matplotlib for all plots
import matplotlib
matplotlib.use("Agg")  # headless-friendly backend
import matplotlib.pyplot as plt

from ecoli.processes.sigma_factor_competition.rnap_sigma_allocator import RNAP_Sigma_Allocator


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
        # include original nested timeseries for Vivarium plotters
        "timeseries": data,
    }


def _extract_series(timeseries: dict, path: tuple[str, ...]) -> list[float]:
    """
    Resolve a sequence from a nested timeseries dict using a tuple path,
    e.g. ('transcription', 'f_sigmaS').
    """
    node = timeseries
    try:
        for key in path:
            node = node[key]
        # Expect node to be a sequence of numeric values
        return list(node)
    except Exception:
        # If any path is missing or malformed, return empty list to be handled upstream
        return []


def _plot_variables_local(timeseries, variables, out_path, title=None, xlabel=None, ylabel=None):
    """
    Local plotting helper that mimics the intent of vivarium.plot_variables but
    also supports title/xlabel/ylabel and writes exactly to out_path.
    - timeseries: dict with "time" and nested dicts containing value arrays
    - variables: list of tuple paths, e.g., [('environment','GLC'), ('transcription','f_sigmaS')]
    - out_path: full output PNG path
    """
    x = np.asarray(timeseries.get("time", []), dtype=float)
    if x.size == 0:
        # Fallback if timeseries uses 't' (not expected for vivarium emitter)
        x = np.asarray(timeseries.get("t", []), dtype=float)

    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.0))

    plotted_any = False
    for path in variables:
        y_list = _extract_series(timeseries, tuple(path))
        if not y_list:
            continue
        y = np.asarray(y_list, dtype=float)
        # Align lengths if needed
        n = min(x.size, y.size)
        if n == 0:
            continue
        ax.plot(x[:n], y[:n], label="/".join(path))
        plotted_any = True

    if not plotted_any:
        # Avoid saving empty plots — create a minimal placeholder with a message
        ax.text(0.5, 0.5, "No data to plot for requested variables.", ha="center", va="center")
        ax.set_axis_off()

    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)

    if plotted_any:
        ax.legend(frameon=False)
        ax.grid(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_plot_variables(timeseries, variables, out_path, title=None, xlabel=None, ylabel=None):
    """
    Helper that wraps local plotting and saves to a specific PNG path.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use the local plotting function to ensure label/title support
    _plot_variables_local(
        timeseries=timeseries,
        variables=variables,
        out_path=str(out_path),
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
    )
    return out_path


def plot_timeseries(
    glc=0.5, total_time=300, out_path="out/processes/rnap/timeseries.png"
):
    series = _run(total_time=total_time, initial_state={"environment": {"GLC": glc}})
    ts = series["timeseries"]
    base = Path(out_path)
    base.parent.mkdir(parents=True, exist_ok=True)

    # Save three focused panels using our local plotter to keep legends readable
    glc_path = base.with_name(base.stem + "_glc.png")
    frac_path = base.with_name(base.stem + "_fractions.png")
    alloc_path = base.with_name(base.stem + "_allocations.png")

    _save_plot_variables(
        ts,
        variables=[("environment", "GLC")],
        out_path=glc_path,
        title="Nutrient",
        xlabel="time (s)",
        ylabel="GLC",
    )

    _save_plot_variables(
        ts,
        variables=[("transcription", "f_sigma70"), ("transcription", "f_sigmaS")],
        out_path=frac_path,
        title="Sigma fractions",
        xlabel="time (s)",
        ylabel="fraction",
    )

    _save_plot_variables(
        ts,
        variables=[("rnap", "E_free"), ("rnap", "E_sigma70"), ("rnap", "E_sigmaS")],
        out_path=alloc_path,
        title="RNAP allocations",
        xlabel="time (s)",
        ylabel="counts",
    )

    return [glc_path, frac_path, alloc_path]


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

    # Build a lightweight timeseries for our local plotter
    dose_ts = {
        "time": levels.tolist(),
        "analysis": {
            "f_sigmaS": fS_ss,
            "f_sigma70": f70_ss,
        },
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _save_plot_variables(
        dose_ts,
        variables=[("analysis", "f_sigmaS"), ("analysis", "f_sigma70")],
        out_path=out_path,
        title="RNAP allocation vs nutrient level",
        xlabel="GLC (constant)",
        ylabel="fraction",
    )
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

    # Heatmap (matplotlib kept for this figure)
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

    # Build a lightweight timeseries for local plotter
    comp_ts = {
        "time": pools.tolist(),
        "analysis": {
            "E_free": E_free_tail,
            "f_sigmaS": fS_tail,
            "f_sigma70": f70_tail,
        },
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _save_plot_variables(
        comp_ts,
        variables=[("analysis", "E_free"), ("analysis", "f_sigmaS"), ("analysis", "f_sigma70")],
        out_path=out_path,
        title=f"Competitor sensitivity (Kd={Kd_comp}, id={comp_id})",
        xlabel=f"{comp_id} pool",
        ylabel="value",
    )
    return out_path


def main():
    base = Path("out/processes/rnap")
    base.mkdir(parents=True, exist_ok=True)

    # 1) Timeseries at a chosen nutrient level (now outputs 3 focused panels)
    plot_timeseries(glc=0.5, total_time=300, out_path=base / "timeseries.png")

    # 2) Nutrient dose–response with stress-favoring σS
    plot_dose_response(n_points=21, total_time=600, out_path=base / "dose_response.png")

    # 3) Sigma ratio map (heatmap)
    plot_sigma_ratio_map(glc=0.2, total_time=600, out_path=base / "sigma_ratio_map.png")

    # 4) Competitor sensitivity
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