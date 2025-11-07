# stringent_figure.py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from vivarium.core.composer import Composite
from vivarium.core.engine import Engine

# Import the process that integrates its ODEs using scipy.integrate.odeint
from stringent_responses import StringentResponseProcess


class AnalysisParams:
    # σS rises under stress (ppGpp), σ70 slightly falls (optional)
    sigmaS_low = 300.0
    sigmaS_high = 7000.0
    k_sS = 2.5
    theta_sS = 1.0

    sigma70_base = 6000.0
    sigma70_drop = 0.20
    k_s70 = 2.0
    theta_s70 = 1.0

    # ppGpp sweep
    pp_min = 0.0
    pp_max = 3.0
    n_pp = 140  # resolution for PP sweep

    # grids
    points_E = 70
    points_sigmaS = 70

    # simulation time to reach quasi-steady per ppGpp setting (s)
    settle_time = 4.0


def _sigmoid(x, k, theta):
    return 1.0 / (1.0 + np.exp(-k * (x - theta)))


def sigma_pools_from_ppGpp(pp, ap: AnalysisParams):
    fracS = _sigmoid(pp, ap.k_sS, ap.theta_sS)
    sigmaS = ap.sigmaS_low + (ap.sigmaS_high - ap.sigmaS_low) * fracS

    frac70 = _sigmoid(pp, ap.k_s70, ap.theta_s70)
    sigma70 = ap.sigma70_base * (1.0 - ap.sigma70_drop * frac70)
    return float(sigma70), float(sigmaS)


def _make_composite(initial_state=None, params=None):
    proc = StringentResponseProcess(params or {})
    processes = {"sr": proc}
    topology = {"sr": {"bulk": ("bulk",), "sigma_state": ("sigma_state",), "rnap_state": ("rnap_state",)}}

    state = {
        "bulk": {"ppGpp": 0.1},
        "sigma_state": {
            "sigma70": proc.parameters["sigma70_init"],
            "sigmaS": proc.parameters["sigmaS_init"],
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


def _run_once(total_time=3.0, initial_state=None, params=None):
    comp = _make_composite(initial_state=initial_state, params=params)
    sim = Engine(composite=comp)
    sim.update(total_time)
    data = sim.emitter.get_timeseries()

    t = np.asarray(data["time"], dtype=float)

    def seq(store, key):
        s = data[store]
        # emitter gives time-aligned series per key
        return np.asarray([s[key][i] for i in range(len(t))], dtype=float)

    return {
        "t": t,
        "ppGpp": seq("bulk", "ppGpp"),
        "sigma70": seq("sigma_state", "sigma70"),
        "sigmaS": seq("sigma_state", "sigmaS"),
        "E_free": seq("rnap_state", "E_free"),
        "E_sigma70": seq("rnap_state", "E_sigma70"),
        "E_sigmaS": seq("rnap_state", "E_sigmaS"),
        "RNAP_rRNA": seq("rnap_state", "RNAP_rRNA"),
        "RNAP_total": seq("rnap_state", "RNAP_total"),
    }


def _tail_mean(ts, key, frac=0.2):
    n = max(1, int(frac * ts["t"].size))
    return float(np.nanmean(ts[key][-n:]))


def _available_RNAP(ts):
    return max(0.0, _tail_mean(ts, "RNAP_total") - _tail_mean(ts, "RNAP_rRNA"))


def _response_ln(E_vals, ES_vals):
    E = np.asarray(E_vals)
    ES = np.asarray(ES_vals)
    m = (E > 0) & (ES > 0)
    E = E[m]; ES = ES[m]
    if E.size < 2:
        return E, np.ones_like(E)
    lx = np.log(E); ly = np.log(ES)
    R = np.zeros_like(lx)
    if lx.size >= 3:
        R[1:-1] = (ly[2:] - ly[:-2]) / (lx[2:] - lx[:-2])
        R[0] = (ly[1] - ly[0]) / (lx[1] - lx[0])
        R[-1] = (ly[-1] - ly[-2]) / (lx[-1] - lx[-2])
    else:
        R[:] = (ly[-1] - ly[0]) / (lx[-1] - lx[0])
    return E, R


def compute_curves(params=None, ap: AnalysisParams = AnalysisParams()):
    pp_levels = np.linspace(ap.pp_min, ap.pp_max, ap.n_pp)

    E_vals, E70_vals, ES_vals = [], [], []
    for pp in pp_levels:
        s70, sS = sigma_pools_from_ppGpp(pp, ap)
        ts = _run_once(
            total_time=ap.settle_time,
            initial_state={"bulk": {"ppGpp": float(pp)}, "sigma_state": {"sigma70": s70, "sigmaS": sS}},
            params=params,
        )
        E_vals.append(_available_RNAP(ts))
        E70_vals.append(_tail_mean(ts, "E_sigma70"))
        ES_vals.append(_tail_mean(ts, "E_sigmaS"))

    E_vals = np.asarray(E_vals)
    sort = np.argsort(E_vals)
    return (
        E_vals[sort],
        np.asarray(E70_vals)[sort],
        np.asarray(ES_vals)[sort],
    )


def compute_heatmaps(params=None, ap: AnalysisParams = AnalysisParams()):
    # Build E axis from ppGpp sweep
    pp_levels = np.linspace(ap.pp_min, ap.pp_max, ap.points_E)
    E_axis = np.zeros(ap.points_E)
    sS_path = np.zeros(ap.points_E)
    for j, pp in enumerate(pp_levels):
        s70, sS = sigma_pools_from_ppGpp(pp, ap)
        ts = _run_once(
            total_time=ap.settle_time,
            initial_state={"bulk": {"ppGpp": float(pp)}, "sigma_state": {"sigma70": s70, "sigmaS": sS}},
            params=params,
        )
        E_axis[j] = _available_RNAP(ts)
        sS_path[j] = sS

    order = np.argsort(E_axis)
    E_axis = E_axis[order]
    sS_path = sS_path[order]

    sigmaS_vals = np.linspace(ap.sigmaS_low, ap.sigmaS_high, ap.points_sigmaS)

    # Pull default params for algebraic allocation
    pdef = StringentResponseProcess.defaults if params is None else {**StringentResponseProcess.defaults, **(params or {})}
    Kd70 = float(pdef["Kd_sigma70"])
    KdS = float(pdef["Kd_sigmaS"])
    sigma70_const = AnalysisParams.sigma70_base

    # EsigmaS(E, sigmaS) heatmap via equilibrium allocation
    Z_Es = np.zeros((ap.points_sigmaS, ap.points_E))
    for j, E in enumerate(E_axis):
        denom = 1.0 + (sigma70_const / Kd70) + (sigmaS_vals / KdS)
        E_free = E / denom
        Z_Es[:, j] = E_free * (sigmaS_vals / KdS)

    # Response along the stress path (as a ridge)
    ES_path = []
    for e, sS in zip(E_axis, sS_path):
        denom = 1.0 + (sigma70_const / Kd70) + (sS / KdS)
        E_free = e / denom
        ES_path.append(E_free * (sS / KdS))
    ES_path = np.asarray(ES_path)
    Ex, R_path = _response_ln(E_axis, ES_path)

    # Rasterize R on nearest σS row for each E column
    Z_R = np.full_like(Z_Es, np.nan, dtype=float)
    for j, Ecol in enumerate(E_axis):
        k = int(np.argmin(np.abs(Ex - Ecol)))
        sS_target = sS_path[k]
        i = int(np.argmin(np.abs(sigmaS_vals - sS_target)))
        Z_R[i, j] = R_path[k]

    return E_axis, sigmaS_vals, Z_Es, (E_axis, sS_path), Z_R, R_path


def make_figure(params=None, ap: AnalysisParams = AnalysisParams(), outdir="out/processes/stringent"):
    out_path = Path(outdir); out_path.mkdir(parents=True, exist_ok=True)

    # Curves (B, C)
    E, E70, ES = compute_curves(params=params, ap=ap)
    p = StringentResponseProcess.defaults if params is None else {**StringentResponseProcess.defaults, **(params or {})}
    Eg = float(p.get("E_growth_ref", 10000.0)); Es = float(p.get("E_stress_ref", 8000.0))

    Ex, R = _response_ln(E, ES)

    # Heatmaps (D, E)
    E_axis, sigmaS_vals, Z_Es, (E_path, sS_path), Z_R, R_path = compute_heatmaps(params=params, ap=ap)

    # Figure layout
    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28)

    # Panel B
    axB = fig.add_subplot(gs[0, 0])
    axB.plot(E, E70, color="tab:blue", label="E·σ70", lw=2)
    axB.plot(E, ES, color="tab:green", label="E·σS", lw=2)
    axB.axvline(Eg, ls="--", color="k", alpha=0.8, label="Eg")
    axB.axvline(Es, ls=":", color="k", alpha=0.8, label="Es")
    axB.set_xlabel("E (available RNAP)")
    axB.set_ylabel("Holoenzyme (molecules)")
    axB.set_title("B: E·σ vs E")
    axB.legend(loc="best")

    # Panel C
    axC = fig.add_subplot(gs[0, 1])
    lo, hi = (Es, Eg) if Es < Eg else (Eg, Es)
    axC.axvspan(lo, hi, color="0.92")
    axC.plot(Ex, R, color="tab:green", lw=2)
    axC.axvline(Eg, ls="--", color="k", alpha=0.8, label="Eg")
    axC.axvline(Es, ls=":", color="k", alpha=0.8, label="Es")
    axC.set_xlabel("E (available RNAP)")
    axC.set_ylabel("Response factor R")
    axC.set_title("C: Response vs E")

    # Panel D
    axD = fig.add_subplot(gs[1, 0])
    imD = axD.imshow(
        Z_Es,
        origin="lower",
        aspect="auto",
        extent=[E_axis[0], E_axis[-1], sigmaS_vals[0], sigmaS_vals[-1]],
        cmap="gray_r",
    )
    axD.plot(E_path, sS_path, "w--", lw=1.8, alpha=0.95)
    axD.set_xlabel("E (available RNAP)")
    axD.set_ylabel("σS (molecules)")
    axD.set_title("D: E·σS heatmap")
    cbD = fig.colorbar(imD, ax=axD, pad=0.01)
    cbD.set_label("E·σS (molecules)")

    # Panel E
    axE = fig.add_subplot(gs[1, 1])
    imE = axE.imshow(
        Z_R,
        origin="lower",
        aspect="auto",
        extent=[E_axis[0], E_axis[-1], sigmaS_vals[0], sigmaS_vals[-1]],
        cmap="gray_r",
        vmin=np.nanmin(R_path),
        vmax=np.nanmax(R_path),
    )
    axE.plot(E_path, sS_path, "w--", lw=1.8, alpha=0.95)
    axE.set_xlabel("E (available RNAP)")
    axE.set_ylabel("σS (molecules)")
    axE.set_title("E: Response ridge")
    cbE = fig.colorbar(imE, ax=axE, pad=0.01)
    cbE.set_label("R = d ln(E·σS) / d ln(E)")

    fig.suptitle("Stringent Response: σ competition under ppGpp (ODE-integrated in vivarium)", y=0.995)
    outfile = out_path / "stringent_response_panels_BCDE.png"
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(outfile, dpi=180)
    plt.close(fig)

    # Save individual panels too (optional)
    return {
        "combined": str(outfile),
    }


if __name__ == "__main__":
    paths = make_figure()
    print("Saved:", paths["combined"])