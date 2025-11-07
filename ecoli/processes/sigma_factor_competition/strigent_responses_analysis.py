
"""
Stringent response analysis following Mauri & Klumpp (2014)

What this script does
- Couples sigma pools to stress (via ppGpp) so that σS increases as E drops.
- Sweeps ppGpp → computes available RNAP E and holoenzyme allocations.
- Plots:
  B) E·σ70 and E·σS vs E with reference Eg, Es
  C) Response factor R = d ln(EσS) / d ln(E) vs E (peaks at crossover)
  D) Heatmap of E·σS(E, σS) with σS(E) stress path overlay
  E) Heatmap of R(E) evaluated along stress path, displayed over (E, σS)

"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from vivarium.core.composer import Composite
from vivarium.core.engine import Engine

from stringent_responses import StringentResponseProcess


# ----------------------- Coupling settings ----------------------- #
class AnalysisParams:
    # σS coupling to stress (ppGpp): sigmoid rise
    sigmaS_low = 300.0      # growth σS
    sigmaS_high = 7000.0    # stress σS
    k_sS = 2.5              # slope of σS sigmoid (vs ppGpp)
    theta_sS = 1.0          # midpoint (ppGpp)

    # Optional small σ70 decrease under stress (can be 0 for constant)
    sigma70_base = 6000.0
    sigma70_drop = 0.20     # fractional drop at high ppGpp (0..1)
    k_s70 = 2.0             # slope
    theta_s70 = 1.0         # midpoint

    # ppGpp sweep range
    pp_min = 0.0
    pp_max = 3.0

    # grids
    n_pp = 120
    points_E = 60
    points_sigmaS = 60


def _sigmoid(x, k, theta):
    return 1.0 / (1.0 + np.exp(-k * (x - theta)))


def sigma_pools_from_ppGpp(pp, ap: AnalysisParams):
    # σS increases with ppGpp (stress)
    frac = _sigmoid(pp, ap.k_sS, ap.theta_sS)
    sigmaS = ap.sigmaS_low + (ap.sigmaS_high - ap.sigmaS_low) * frac

    # σ70 slightly decreases with stress (optional)
    frac70 = _sigmoid(pp, ap.k_s70, ap.theta_s70)
    sigma70 = ap.sigma70_base * (1.0 - ap.sigma70_drop * frac70)
    return float(sigma70), float(sigmaS)


# ----------- Sim runner ----------------------- #
def _create_composite(initial_state=None, params=None):
    proc = StringentResponseProcess(params or {})
    processes = {"sr": proc}
    topology = {
        "sr": {"bulk": ("bulk",), "sigma_state": ("sigma_state",), "rnap_state": ("rnap_state",)},
    }

    state = {
        "bulk": {"ppGpp": 0.1},
        "sigma_state": {"sigma70": proc.parameters["sigma70_init"],
                        "sigmaS": proc.parameters["sigmaS_init"]
                        },
        "rnap_state": {},
    }

    if initial_state:
        for k, v in initial_state.items():
            if isinstance(state.get(k), dict) and isinstance(v, dict):
                state[k].update(v)
            else:
                state[k] = v

    return Composite({"processes": processes, "topology": topology, "state": state})


def _run(total_time=2.0, initial_state=None, params=None):
    comp = _create_composite(initial_state=initial_state, params=params)
    sim = Engine(composite=comp)
    sim.update(total_time)
    data = sim.emitter.get_timeseries()

    t = np.asarray(data["time"], dtype=float)

    def seq(store, key, default=None):
        if key not in store:
            return np.full_like(t, np.nan, dtype=float) if default is None else np.full_like(t, default, dtype=float)
        return np.asarray([store[key][i] for i in range(len(t))], dtype=float)

    bulk = data["bulk"]; rnap = data["rnap_state"]; sig = data["sigma_state"]

    return {
        "t": t,
        "ppGpp": seq(bulk, "ppGpp"),
        "sigma70": seq(sig, "sigma70"),
        "sigmaS": seq(sig, "sigmaS"),
        "E_free": seq(rnap, "E_free"),
        "E_sigma70": seq(rnap, "E_sigma70"),
        "E_sigmaS": seq(rnap, "E_sigmaS"),
        "RNAP_rRNA": seq(rnap, "RNAP_rRNA"),
        "RNAP_total": seq(rnap, "RNAP_total"),
    }


def _tail_mean(series_dict, key):
    w = max(1, int(0.1 * series_dict["t"].size))
    return float(np.nanmean(series_dict[key][-w:]))


def _E_available(series):
    return max(0.0, _tail_mean(series, "RNAP_total") - _tail_mean(series, "RNAP_rRNA"))


# ----------------------- Panels ----------------------- #
def panel_B(params=None, ap: AnalysisParams = AnalysisParams(),
            out_path="out/processes/stringent/panel_B_Esigma_vs_E.png"):
    levels = np.linspace(ap.pp_min, ap.pp_max, ap.n_pp)
    E_vals, E70_vals, ES_vals = [], [], []

    for pp in levels:
        s70, sS = sigma_pools_from_ppGpp(pp, ap)
        s = _run(initial_state={"bulk": {"ppGpp": float(pp)},
                                "sigma_state": {"sigma70": s70, "sigmaS": sS}},
                 params=params)
        E = _E_available(s)
        E70_vals.append(_tail_mean(s, "E_sigma70"))
        ES_vals.append(_tail_mean(s, "E_sigmaS"))
        E_vals.append(E)

    E_vals = np.asarray(E_vals)
    order = np.argsort(E_vals)
    E_sorted = E_vals[order]
    E70_sorted = np.asarray(E70_vals)[order]
    ES_sorted = np.asarray(ES_vals)[order]

    p = StringentResponseProcess.defaults if params is None else {**StringentResponseProcess.defaults, **(params or {})}
    Eg, Es = float(p.get("E_growth_ref", 10000.0)), float(p.get("E_stress_ref", 8000.0))

    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.plot(E_sorted, E70_sorted, color="tab:blue", label="E·σ70")
    ax.plot(E_sorted, ES_sorted, color="tab:green", label="E·σS")
    ax.axvline(Eg, ls="--", color="k", alpha=0.7, label="Eg")
    ax.axvline(Es, ls=":", color="k", alpha=0.7, label="Es")
    ax.set_xlabel("Available RNAP E (molecules)")
    ax.set_ylabel("Holoenzyme (molecules)")
    ax.set_title("E·σ vs E (with σS↑ under stress)")
    ax.legend(loc="best")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def _response_factor_ln(Ex, ESx):
    # R = d ln(ES) / d ln(E) via finite differences (central)
    Ex = np.asarray(Ex); ESx = np.asarray(ESx)
    # avoid non-positive for logs
    mask = (Ex > 0) & (ESx > 0)
    Ex, ESx = Ex[mask], ESx[mask]
    lx, ly = np.log(Ex), np.log(ESx)
    R = np.zeros_like(lx)
    if len(lx) >= 3:
        R[1:-1] = (ly[2:] - ly[:-2]) / (lx[2:] - lx[:-2])
        R[0] = (ly[1] - ly[0]) / (lx[1] - lx[0])
        R[-1] = (ly[-1] - ly[-2]) / (lx[-1] - lx[-2])
    else:
        R[:] = 1.0
    return Ex, R


def panel_C(params=None, ap: AnalysisParams = AnalysisParams(),
            out_path="out/processes/stringent/panel_C_response_vs_E.png"):
    # Sweep ppGpp with coupled sigmas; compute R along the trajectory
    levels = np.linspace(ap.pp_min, ap.pp_max, ap.n_pp)
    E_vals, ES_vals = [], []

    for pp in levels:
        s70, sS = sigma_pools_from_ppGpp(pp, ap)
        s = _run(initial_state={"bulk": {"ppGpp": float(pp)},
                                "sigma_state": {"sigma70": s70, "sigmaS": sS}},
                 params=params)
        E_vals.append(_E_available(s))
        ES_vals.append(_tail_mean(s, "E_sigmaS"))

    order = np.argsort(E_vals)
    E_sorted = np.asarray(E_vals)[order]
    ES_sorted = np.asarray(ES_vals)[order]
    Ex, R = _response_factor_ln(E_sorted, ES_sorted)

    p = StringentResponseProcess.defaults if params is None else {**StringentResponseProcess.defaults, **(params or {})}
    Eg, Es = float(p.get("E_growth_ref", 10000.0)), float(p.get("E_stress_ref", 8000.0))
    lo, hi = (Es, Eg) if Es < Eg else (Eg, Es)

    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.plot(Ex, R, color="tab:green", label="Response σS = d ln(EσS)/d ln(E)")
    ax.axvspan(lo, hi, color="0.92")
    ax.axvline(Eg, ls="--", color="k", alpha=0.7, label="Eg")
    ax.axvline(Es, ls=":", color="k", alpha=0.7, label="Es")
    ax.set_xlabel("Available RNAP E (molecules)")
    ax.set_ylabel("Response factor")
    ax.set_title("σS response vs E (peaked near crossover)")
    ax.legend(loc="best")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def panel_D_E_maps(params=None, ap: AnalysisParams = AnalysisParams(),
                   out_path_D="out/processes/stringent/panel_D_EsigmaS_heatmap.png",
                   out_path_E="out/processes/stringent/panel_E_response_heatmap.png"):
    # Build an E grid by sweeping ppGpp at baseline sigmas (for x-axis span)
    pp_levels = np.linspace(ap.pp_min, ap.pp_max, ap.points_E)
    E_axis = np.zeros(ap.points_E)
    s70g, sSg = sigma_pools_from_ppGpp(ap.pp_min, ap)  # unused; just a call showcase
    for j, pp in enumerate(pp_levels):
        s70, sS = sigma_pools_from_ppGpp(pp, ap)
        s = _run(initial_state={"bulk": {"ppGpp": float(pp)},
                                "sigma_state": {"sigma70": s70, "sigmaS": sS}},
                 params=params)
        E_axis[j] = _E_available(s)

    idx = np.argsort(E_axis)
    E_axis = E_axis[idx]

    # SigmaS vertical axis
    sigmaS_vals = np.linspace(ap.sigmaS_low, ap.sigmaS_high, ap.points_sigmaS)

    # Pull Kd and sigma70 constant for the grid computation;
    # we will overlay the stress path σS(E) separately.
    pdef = StringentResponseProcess.defaults if params is None else {**StringentResponseProcess.defaults, **(params or {})}
    Kd70 = float(pdef["Kd_sigma70"]); KdS = float(pdef["Kd_sigmaS"])
    sigma70_const = AnalysisParams.sigma70_base

    # Algebraic allocation map: E·σS(E, σS)
    Z_Es = np.zeros((ap.points_sigmaS, ap.points_E))
    for j, E in enumerate(E_axis):
        denom = 1.0 + (sigma70_const / Kd70) + (sigmaS_vals / KdS)
        E_free = E / denom
        Z_Es[:, j] = E_free * (sigmaS_vals / KdS)

    # Panel D
    outD = Path(out_path_D); outD.parent.mkdir(parents=True, exist_ok=True)
    figD, axD = plt.subplots(figsize=(7.2, 5.2))
    imD = axD.imshow(
        Z_Es,
        origin="lower",
        aspect="auto",
        extent=[E_axis[0], E_axis[-1], sigmaS_vals[0], sigmaS_vals[-1]],
        cmap="gray_r",
    )
    axD.set_xlabel("E (available RNAP)")
    axD.set_ylabel("σS pool (molecules)")
    cbD = plt.colorbar(imD, ax=axD); cbD.set_label("E·σS (molecules)")
    axD.set_title("E·σAlt heatmap (σAlt ≡ σS)")

    # Overlay stress path σS(E) derived from ppGpp → (E, σS)
    # Recompute the path on a dense sweep for smooth line
    pp_dense = np.linspace(ap.pp_min, ap.pp_max, 200)
    E_path, sS_path = [], []
    for pp in pp_dense:
        s70, sS = sigma_pools_from_ppGpp(pp, ap)
        s = _run(initial_state={"bulk": {"ppGpp": float(pp)},
                                "sigma_state": {"sigma70": s70, "sigmaS": sS}},
                 params=params)
        E_path.append(_E_available(s)); sS_path.append(sS)

    # Convert to arrays and sort once; reuse consistently
    E_path = np.asarray(E_path)
    sS_path = np.asarray(sS_path)
    order = np.argsort(E_path)
    E_path_sorted = E_path[order]
    sS_path_sorted = sS_path[order]

    axD.plot(E_path_sorted, sS_path_sorted, 'w--', lw=1.5, alpha=0.9)
    figD.tight_layout(); figD.savefig(outD, dpi=150); plt.close(figD)

    # Panel E: Response map. We compute R(E) only along the stress path and render it as a “ridge”
    # across the heatmap domain for visual comparison.
    # First compute R on the path (finite-difference)
    # Re-evaluate ES along the path to match E ordering
    ES_path = []
    for e, sS in zip(E_path_sorted, sS_path_sorted):
        denom = 1.0 + (sigma70_const / Kd70) + (sS / KdS)
        E_free = e / denom
        ES_path.append(E_free * (sS / KdS))
    ES_path = np.asarray(ES_path)
    Ex, R_path = _response_factor_ln(E_path_sorted, ES_path)

    # Rasterize R as a narrow band around the path to display on σS vs E plane
    Z_R = np.full_like(Z_Es, np.nan)
    # For each x-bin (E column), find the closest row (σS) to the path point and assign R
    for j, Ecol in enumerate(E_axis):
        # find nearest E in Ex
        k = int(np.argmin(np.abs(Ex - Ecol)))
        sS_target = sS_path_sorted[k]
        i = int(np.argmin(np.abs(sigmaS_vals - sS_target)))
        Z_R[i, j] = R_path[k]

    outE = Path(out_path_E); outE.parent.mkdir(parents=True, exist_ok=True)
    figE, axE = plt.subplots(figsize=(7.2, 5.2))
    imE = axE.imshow(
        Z_R,
        origin="lower",
        aspect="auto",
        extent=[E_axis[0], E_axis[-1], sigmaS_vals[0], sigmaS_vals[-1]],
        cmap="gray_r",
        vmin=np.nanmin(R_path),
        vmax=np.nanmax(R_path),
    )
    axE.set_xlabel("E (available RNAP)")
    axE.set_ylabel("σS pool (molecules)")
    cbE = plt.colorbar(imE, ax=axE); cbE.set_label("Response factor (ridge along stress path)")
    axE.set_title("Response heatmap R")
    # Overlay the path for clarity
    axE.plot(E_path_sorted, sS_path_sorted, 'w--', lw=1.5, alpha=0.9)
    figE.tight_layout(); figE.savefig(outE, dpi=150); plt.close(figE)

    return outD, outE


def main():
    base = Path("out/processes/stringent")
    base.mkdir(parents=True, exist_ok=True)

    panel_B(out_path=base / "panel_B_Esigma_vs_E.png")
    panel_C(out_path=base / "panel_C_response_vs_E.png")
    panel_D_E_maps(
        out_path_D=base / "panel_D_EsigmaS_heatmap.png",
        out_path_E=base / "panel_E_response_heatmap.png",
    )

    print(f"Saved plots to: {base.resolve()}")


if __name__ == "__main__":
    main()