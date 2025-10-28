import matplotlib
matplotlib.use("Agg")  # headless backend

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple


from vivarium.core.process import Process
from vivarium.core.composer import Composite
from vivarium.core.engine import Engine

def _latest_list(values: Any) -> List[Any]:
    """
    Accept either:
      - a flat list (['id1', 'id2', ...]) -> returns it as-is
      - a list-over-time ([[], [], ['id1', 'id2'], ...]) -> returns latest non-empty
      - anything else -> returns []
    """
    if isinstance(values, list):
        # flat list of strings
        if not values:
            return []
        # list-over-time (list of lists)
        if isinstance(values[0], list):
            for item in reversed(values):
                if item:
                    return list(item)
            return []
        # already a flat list
        return list(values)
    return []

def extract_promoters(data: Dict[str, Any]) -> Tuple[List[str], List[str], List[float]]:
    prom = data.get("promoters", {}) or {}

    prom_ids = _latest_list(prom.get("ids", []))
    sigma_of = _latest_list(prom.get("sigma_of", []))
    k_init = _latest_list(prom.get("k_base", []))

    # Validate and normalize lengths
    n = len(prom_ids)
    if sigma_of and len(sigma_of) != n:
        raise ValueError("promoters.sigma_of must be the same length as promoters.ids")

    if not k_init or len(k_init) != n:
        k_init = [1.0] * n

    return prom_ids, sigma_of, k_init


class SigmaS_StationaryPromoter(Process):
    """
    Sigma S (RpoS) promoter activation under stress and stationary phase.

    Inputs (ports):
      - bulk:
          RpoS: float-like molecule count or activity proxy
      - environment:
          stress_level: float in [0, 1] (default 0.0)
          growth_rate: float (relative scale OK; default 1.0)
      - promoters:
          ids: List[str]
          sigma_of: List[str] values in {"S", "70"} (case-insensitive ok)
          k_base: Optional[List[float]] baseline per-promoter multipliers

    Outputs (port 'transcription'):
      - f_sigmaS: float
      - f_sigma70: float
      - promoter_initiation_rates: Dict[str, float] keyed by promoters.ids
    """

    name = "sigmaS_stationary_promoter"

    defaults = {
        # Hill for RpoS activity -> σS drive
        "K_RpoS": 100.0,  # half-activation in same units as bulk["RpoS"]
        "n_RpoS": 2.0,    # cooperativity
        # Stress and stationary mixing
        "stationary_growth_threshold": 0.2,  # below this => stationary bias
        "stress_weight": 0.6,    # weight on stress vs stationary in σS gate
        "stationary_weight": 0.4,
        # Floor/ceiling to keep fractions well-defined
        "eps": 1e-12,
        # Optional maximum σS preference scaling
        "sigmaS_cap": 0.95,
        # Optionally, keep a baseline σ70 even at high stress
        "sigma70_floor": 0.05,
        # Emit outputs in schema
        "emit_outputs": True,
    }

    def __init__(self, parameters: Optional[Dict[str, Any]] = None):
        super().__init__(parameters)
        self.K = float(self.parameters["K_RpoS"])
        self.n = float(self.parameters["n_RpoS"])
        self.g_thresh = float(self.parameters["stationary_growth_threshold"])
        self.w_stress = float(self.parameters["stress_weight"])
        self.w_stat = float(self.parameters["stationary_weight"])
        self.eps = float(self.parameters["eps"])
        self.sS_cap = float(self.parameters["sigmaS_cap"])
        self.s70_floor = float(self.parameters["sigma70_floor"])
        self.emit = bool(self.parameters["emit_outputs"])

    def ports_schema(self) -> Dict[str, Any]:
        return {
            "bulk": {
                "RpoS": {"_default": 0.0, "_updater": "set"},
            },
            "environment": {
                "stress_level": {"_default": 0.0, "_updater": "set"},
                "growth_rate": {"_default": 1.0, "_updater": "set"},
            },
            "promoters": {
                "ids": {"_default": [], "_updater": "set"},
                "sigma_of": {"_default": [], "_updater": "set"},
                "k_base": {"_default": [], "_updater": "set"},
            },
            "transcription": {
                "f_sigmaS": {"_default": 0.1, "_updater": "set", "_emit": self.emit},
                "f_sigma70": {"_default": 0.9, "_updater": "set", "_emit": self.emit},
                "promoter_initiation_rates": {
                    "_default": {},
                    "_updater": "set",
                    "_emit": self.emit,
                },
            },
        }

    @staticmethod
    def _hill(x: float, K: float, n: float) -> float:
        xn = float(x) ** n
        Kn = float(K) ** n
        return xn / (Kn + xn + 1e-30)

    def _sigma_fractions(self, RpoS: float, stress_level: float, growth_rate: float):
        # RpoS-driven σS activity via Hill
        s_activity = self._hill(RpoS, self.K, self.n)

        # Stationary gate: 1 if growth below threshold, else taper
        if growth_rate <= self.g_thresh:
            stat_gate = 1.0
        else:
            span = max(self.g_thresh, 1e-12)
            stat_gate = max(0.0, 1.0 - (growth_rate - self.g_thresh) / span)
        stat_gate = float(np.clip(stat_gate, 0.0, 1.0))

        # Blend stress and stationary influence; clamp
        stress_level = float(np.clip(stress_level, 0.0, 1.0))
        blended = self.w_stress * stress_level + self.w_stat * stat_gate
        blended = float(np.clip(blended, 0.0, 1.0))

        # Effective σS fraction proposal
        fS = s_activity * blended
        fS = float(np.clip(fS, 0.0, self.sS_cap))

        # Ensure σ70 retains a small floor
        f70 = max(self.s70_floor, 1.0 - fS)
        total = fS + f70
        if total <= self.eps:
            return 0.0, 1.0
        return fS / total, f70 / total

    @staticmethod
    def _norm_sigma_label(x: str) -> str:
        x = (x or "").strip().lower()
        if x in {"s", "σs", "sigmas", "rpos"}:
            return "S"
        if x in {"70", "σ70", "rpod"}:
            return "70"
        return x

    def next_update(self, timestep: float, states: Dict[str, Any]) -> Dict[str, Any]:
        # Inputs
        RpoS = float(states["bulk"].get("RpoS", 0.0))
        stress = float(states["environment"].get("stress_level", 0.0))
        growth = float(states["environment"].get("growth_rate", 1.0))

        ids: List[str] = list(states["promoters"].get("ids", []))
        sigma_of_raw: List[str] = list(states["promoters"].get("sigma_of", []))
        k_base: List[float] = list(states["promoters"].get("k_base", []))
        n = len(ids)
        if len(sigma_of_raw) != n:
            raise ValueError("promoters.sigma_of must be same length as promoters.ids")
        if not k_base or len(k_base) != n:
            k_base = [1.0] * n

        sigma_of = [self._norm_sigma_label(s) for s in sigma_of_raw]

        # Fractions
        fS, f70 = self._sigma_fractions(RpoS, stress, growth)

        # Per-promoter rates
        rates: Dict[str, float] = {}
        for i, pid in enumerate(ids):
            pref = sigma_of[i]
            base = float(k_base[i])
            if pref == "S":
                rates[pid] = base * fS
            elif pref == "70":
                rates[pid] = base * f70
            else:
                # Unknown preference: neutral share
                rates[pid] = base * 0.5 * (fS + f70)

        return {
            "transcription": {
                "f_sigmaS": fS,
                "f_sigma70": f70,
                "promoter_initiation_rates": rates,
            }
        }



def create_composite():
    """
    Build a simple composite with a single SigmaS_StationaryPromoter process.
    Promoters include two σS-preferred stress genes and one σ70 rRNA promoter.
    """
    proc = SigmaS_StationaryPromoter({})

    processes = {"sigmaS": proc}
    topology = {
        "sigmaS": {
            "bulk": ("bulk",),
            "environment": ("environment",),
            "promoters": ("promoters",),
            "transcription": ("transcription",),
        }
    }

    state = {
        "bulk": {
            "RpoS": 150.0,  # toy RpoS pool (adjust to see σS fraction move)
        },
        "environment": {
            "stress_level": 0.7,   # 0..1
            "growth_rate": 0.1,    # below stationary threshold => σS bias
        },
        "promoters": {
            "ids": ["dps", "katE", "rrnB_P1"],
            "sigma_of": ["S", "S", "70"],
            "k_base": [1.0, 1.2, 4.0],
        },
        "transcription": {},  # filled by process
    }

    return Composite({"processes": processes, "topology": topology, "state": state})


def run_and_plot(total_time=300, out_path="out/processes/sigmaS/sigmaS_timeseries.png"):
    comp = create_composite()
    sim = Engine(composite=comp)
    sim.update(total_time)

    # Extract timeseries
    data = sim.emitter.get_timeseries()
    t = np.asarray(data["time"], dtype=float)

    tx = data.get("transcription", {})
    fS = np.asarray([tx.get("f_sigmaS", [0.0]*len(t))[i] for i in range(len(t))], dtype=float)
    f70 = np.asarray([tx.get("f_sigma70", [0.0]*len(t))[i] for i in range(len(t))], dtype=float)

    # promoter rates over time may be:
    # - list-of-dicts (one dict per time)
    # - dict-of-lists (one list per promoter)
    prom_ids, sigma_of, k_init = extract_promoters(data)

    rates_store = tx.get("promoter_initiation_rates", {})
    nT = len(t)

    # Build a matrix time x promoters
    if isinstance(rates_store, list):
        # list-of-dicts
        if not prom_ids:
            # try to infer from the last non-empty dict
            for entry in reversed(rates_store):
                if isinstance(entry, dict) and entry:
                    prom_ids = sorted(entry.keys())
                    break
        R = np.zeros((nT, len(prom_ids)), dtype=float)
        for i in range(nT):
            rdict = rates_store[i] if i < len(rates_store) and isinstance(rates_store[i], dict) else {}
            for j, pid in enumerate(prom_ids):
                R[i, j] = float(rdict.get(pid, 0.0))
    elif isinstance(rates_store, dict):
        # dict-of-lists
        if not prom_ids:
            prom_ids = sorted(rates_store.keys())
        R = np.zeros((nT, len(prom_ids)), dtype=float)
        for j, pid in enumerate(prom_ids):
            series = rates_store.get(pid, [])
            for i in range(nT):
                if i < len(series):
                    R[i, j] = float(series[i] or 0.0)
    else:
        # unknown structure; fallback to zeros
        R = np.zeros((nT, len(prom_ids)), dtype=float)

    # Plot
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(2, 1, figsize=(7.5, 7.2), sharex=True)

    axs[0].plot(t, fS, label="f_sigmaS", color="tab:orange")
    axs[0].plot(t, f70, label="f_sigma70", color="tab:blue")
    axs[0].set_ylabel("sigma fractions")
    axs[0].legend(loc="best")

    for j, pid in enumerate(prom_ids):
        axs[1].plot(t, R[:, j], label=pid)
    axs[1].set_ylabel("promoter initiation rate (relative)")
    axs[1].set_xlabel("time (s)")
    axs[1].legend(loc="best", ncols=min(3, len(prom_ids)))

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"Saved plot to: {out_path.resolve()}")


if __name__ == "__main__":
    run_and_plot(total_time=300, out_path="out/processes/sigmaS/sigmaS_timeseries.png")