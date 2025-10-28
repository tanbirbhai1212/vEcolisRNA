# single_file_sigmaS_demo.py
import matplotlib
matplotlib.use("Agg")  # headless backend

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from vivarium.core.process import Process
from vivarium.core.composer import Composite
from vivarium.core.engine import Engine

# Optional: pull promoter/RNA config from a simdata pickle like transcript_initiation.py does
try:
    # This import follows the pattern used by transcript_initiation.py via sim_data.py
    from sim_data import LoadSimData  # noqa: F401
except Exception:
    LoadSimData = None  # If not available, we can still run the built-in demo


def _latest_list(values: Any) -> List[Any]:
    """
    Accept either:
      - a flat list (['id1', 'id2', ...]) -> returns it as-is
      - a list-over-time ([[], [], ['id1', 'id2'], ...]) -> returns latest non-empty
      - anything else -> returns []
    """
    if isinstance(values, list):
        if not values:
            return []
        if isinstance(values[0], list):
            for item in reversed(values):
                if item:
                    return list(item)
            return []
        return list(values)
    return []


def extract_promoters(data: Dict[str, Any]) -> Tuple[List[str], List[str], List[float]]:
    prom = data.get("promoters", {}) or {}

    prom_ids = _latest_list(prom.get("ids", []))
    sigma_of = _latest_list(prom.get("sigma_of", []))
    k_init = _latest_list(prom.get("k_base", []))

    n = len(prom_ids)
    if sigma_of and len(sigma_of) != n:
        raise ValueError("promoters.sigma_of must be the same length as promoters.ids")
    if not k_init or len(k_init) != n:
        k_init = [1.0] * n

    return prom_ids, sigma_of, k_init


def promoters_from_simdata(sim_data_path: str, media_id: str = "minimal") -> Tuple[List[str], List[str], List[float]]:
    """
    Load promoter-like inputs from the same source used by transcript_initiation.py.
    - prom_ids from rna_data["id"]
    - sigma_of mapped simply: rRNA -> '70', others -> 'S'
    - k_base from basal_prob (relative baseline initiation bias)
    """
    if LoadSimData is None:
        raise RuntimeError("sim_data.LoadSimData is not available in this environment.")

    lsd = LoadSimData(sim_data_path=sim_data_path, fixed_media=media_id, condition=media_id)
    cfg = lsd.get_transcript_initiation_config()

    rna_data = cfg["rna_data"]
    prom_ids = list(rna_data["id"])
    is_rRNA = np.array(rna_data["is_rRNA"], dtype=bool)

    sigma_of = ["70" if is_rRNA[i] else "S" for i in range(len(prom_ids))]
    # Use basal_prob as relative baseline multipliers; ensure float list
    k_base = [float(x) for x in np.asarray(cfg["basal_prob"], dtype=float).tolist()]

    # Normalize k_base to avoid extremely small/large numerical ranges in plotting
    total = sum(k_base) or 1.0
    k_base = [x / total for x in k_base]
    return prom_ids, sigma_of, k_base


class SigmaS_StationaryPromoter(Process):
    """
    Sigma S (RpoS) promoter activation under stress and stationary phase.
    Emits:
      - f_sigmaS, f_sigma70
      - promoter_initiation_rates: Dict[str, float]
    """

    name = "sigmaS_stationary_promoter"

    defaults = {
        "K_RpoS": 100.0,
        "n_RpoS": 2.0,
        "stationary_growth_threshold": 0.2,
        "stress_weight": 0.6,
        "stationary_weight": 0.4,
        "eps": 1e-12,
        "sigmaS_cap": 0.95,
        "sigma70_floor": 0.05,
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
            "bulk": {"RpoS": {"_default": 0.0, "_updater": "set"}},
            "environment": {
                "stress_level": {"_default": 0.0, "_updater": "set"},
                "growth_rate": {"_default": 1.0, "_updater": "set"},
                "media_id": {"_default": "minimal", "_updater": "set"},
            },
            "promoters": {
                "ids": {"_default": [], "_updater": "set"},
                "sigma_of": {"_default": [], "_updater": "set"},
                "k_base": {"_default": [], "_updater": "set"},
            },
            "transcription": {
                "f_sigmaS": {"_default": 0.1, "_updater": "set", "_emit": self.emit},
                "f_sigma70": {"_default": 0.9, "_updater": "set", "_emit": self.emit},
                "promoter_initiation_rates": {"_default": {}, "_updater": "set", "_emit": self.emit},
            },
        }

    @staticmethod
    def _hill(x: float, K: float, n: float) -> float:
        xn = float(x) ** n
        Kn = float(K) ** n
        return xn / (Kn + xn + 1e-30)

    def _sigma_fractions(self, RpoS: float, stress_level: float, growth_rate: float):
        s_activity = self._hill(RpoS, self.K, self.n)
        if growth_rate <= self.g_thresh:
            stat_gate = 1.0
        else:
            span = max(self.g_thresh, 1e-12)
            stat_gate = max(0.0, 1.0 - (growth_rate - self.g_thresh) / span)
        stat_gate = float(np.clip(stat_gate, 0.0, 1.0))

        stress_level = float(np.clip(stress_level, 0.0, 1.0))
        blended = float(np.clip(self.w_stress * stress_level + self.w_stat * stat_gate, 0.0, 1.0))

        fS = float(np.clip(s_activity * blended, 0.0, self.sS_cap))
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

        fS, f70 = self._sigma_fractions(RpoS, stress, growth)

        rates: Dict[str, float] = {}
        for i, pid in enumerate(ids):
            base = float(k_base[i])
            pref = sigma_of[i]
            if pref == "S":
                rates[pid] = base * fS
            elif pref == "70":
                rates[pid] = base * f70
            else:
                rates[pid] = base * 0.5 * (fS + f70)

        return {"transcription": {"f_sigmaS": fS, "f_sigma70": f70, "promoter_initiation_rates": rates}}


def create_composite(sim_data_path: Optional[str] = None, media_id: str = "minimal"):
    """
    Build a composite with a single SigmaS_StationaryPromoter process.
    If sim_data_path is provided, initialize promoters from the simdata pickle
    as transcript_initiation.py does.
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

    # Default/demo state
    promoters_state = {
        "ids": ["dps", "katE", "rrnB_P1"],
        "sigma_of": ["S", "S", "70"],
        "k_base": [1.0, 1.2, 4.0],
    }

    # If requested, derive promoter inputs from simdata pickle
    if sim_data_path:
        try:
            ids, sigmas, kbase = promoters_from_simdata(sim_data_path, media_id=media_id)
            promoters_state = {"ids": ids, "sigma_of": sigmas, "k_base": kbase}
        except Exception as e:
            # Fall back to demo promoters but surface the issue clearly
            print(f"[warn] Failed to load promoters from simdata: {e}. Falling back to demo promoters.")

    state = {
        "bulk": {"RpoS": 150.0},
        "environment": {"stress_level": 0.7, "growth_rate": 0.1, "media_id": media_id},
        "promoters": promoters_state,
        "transcription": {},
    }

    return Composite({"processes": processes, "topology": topology, "state": state})


def run_and_plot(
    total_time=300,
    out_path="out/processes/sigmaS/sigmaS_timeseries.png",
    sim_data_path: Optional[str] = None,
    media_id: str = "minimal",
):
    comp = create_composite(sim_data_path=sim_data_path, media_id=media_id)
    sim = Engine(composite=comp)
    sim.update(total_time)

    # Extract timeseries
    data = sim.emitter.get_timeseries()
    t = np.asarray(data["time"], dtype=float)
    tx = data.get("transcription", {})

    # Be robust to missing keys
    fS_series = tx.get("f_sigmaS", [0.0] * len(t))
    f70_series = tx.get("f_sigma70", [0.0] * len(t))
    fS = np.asarray([fS_series[i] if i < len(fS_series) else 0.0 for i in range(len(t))], dtype=float)
    f70 = np.asarray([f70_series[i] if i < len(f70_series) else 0.0 for i in range(len(t))], dtype=float)

    # promoter rates over time may be:
    # - list-of-dicts (one dict per time)
    # - dict-of-lists (one list per promoter)
    prom_ids, _, _ = extract_promoters(data)
    rates_store = tx.get("promoter_initiation_rates", {})
    nT = len(t)

    if isinstance(rates_store, list):
        if not prom_ids:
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
        if not prom_ids:
            prom_ids = sorted(rates_store.keys())
        R = np.zeros((nT, len(prom_ids)), dtype=float)
        for j, pid in enumerate(prom_ids):
            series = rates_store.get(pid, [])
            for i in range(nT):
                if i < len(series):
                    R[i, j] = float(series[i] or 0.0)
    else:
        R = np.zeros((nT, len(prom_ids)), dtype=float)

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
    if len(prom_ids) > 0:
        axs[1].legend(loc="best", ncols=min(3, len(prom_ids)))

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"Saved plot to: {out_path.resolve()}")


if __name__ == "__main__":
    # Example:
    # run_and_plot(total_time=300, sim_data_path="path/to/simData.cPickle", media_id="minimal")
    run_and_plot(total_time=300, out_path="out/processes/sigmaS/sigmaS_timeseries.png")