from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Any
import numpy as np
from vivarium.core.process import Process

AVOGADRO = 6.02214076e23


class SigmaCompetition(Process):
    """
    Sigma factor competition (RpoD vs RpoS) following a mass-action equilibrium:

      f_i = (Ka_i * [Si]) / (1 + sum_j Ka_j * [Sj])
      [E·Si] = [E]_active * f_i
      weight_p = k_init_p * [E·Si(p)]

    Ports
    - bulk: molecule counts for core RNAP and sigma factors (+ optional ppGpp, Crl)
    - global: cell volume in liters (float at 'volume')
    - promoters (input): definitions for promoters
        - ids: List[str]               unique promoter ids
        - sigma_of: List[str]          same length, values in sigma_names
        - k_init: Optional[List[float]] per-promoter initiation scaling (default 1.0)
    - transcription (output):
        - promoter_weights: np.ndarray shape (n_promoters,) normalized weights
        - E_active: float  (molecules)
        - E_sigma: Dict[str, float]  (molecules) allocation to each sigma

    Parameters
    - rnap_core_key: str            bulk key for core RNAP
    - sigma_keys: Dict[str, str]    mapping sigma_name -> bulk key
      e.g., {"rpoD": "<RPO_D_KEY>", "rpoS": "<RPO_S_KEY>"}
    - Ka: Dict[str, float]          association constants per sigma (relative scale OK)
    - crl_key: Optional[str]        bulk key for Crl (boolean presence considered)
    - crl_boost: float              multiplier for RpoS effective Ka when Crl present
    - ppGpp_key: Optional[str]      bulk key for ppGpp molecules
    - frac_active_defaults:
        - mode: "constant" or "hill"
        - constant: float (if mode == "constant")
        - hill: Dict[str, float] with keys "alpha", "K", "h"
          frac_active = 1 / (1 + alpha * (ppGpp / K)^h)
    - sigma_names: List[str]        order for sigma outputs, defaults to keys of sigma_keys
    """

    name = "sigma-competition"

    defaults = {
        "rnap_core_key": "<RNAP_CORE>",
        "sigma_keys": {"rpoD": "<RPO_D>", "rpoS": "<RPO_S>"},
        "Ka": {"rpoD": 1.0, "rpoS": 0.5},
        "crl_key": None,
        "crl_boost": 1.0,
        "ppGpp_key": None,
        "frac_active_defaults": {"mode": "constant", "constant": 1.0},
        "sigma_names": None,  # inferred from sigma_keys if None
        "emit_outputs": True,
    }

    def __init__(self, parameters: Optional[Mapping[str, Any]] = None):
        super().__init__(parameters)

        self.rnap_core_key: str = self.parameters["rnap_core_key"]
        self.sigma_keys: Dict[str, str] = dict(self.parameters["sigma_keys"])
        self.sigma_names: List[str] = (
            list(self.sigma_keys.keys())
            if self.parameters.get("sigma_names") is None
            else list(self.parameters["sigma_names"])
        )
        self.Ka: Dict[str, float] = dict(self.parameters["Ka"])
        self.crl_key: Optional[str] = self.parameters.get("crl_key")
        self.crl_boost: float = float(self.parameters.get("crl_boost", 1.0))
        self.ppGpp_key: Optional[str] = self.parameters.get("ppGpp_key")
        self.frac_active_defaults: Dict[str, Any] = dict(
            self.parameters["frac_active_defaults"]
        )
        self.emit_outputs: bool = bool(self.parameters.get("emit_outputs", True))

        # precompute schema lists
        self._bulk_keys = [self.rnap_core_key] + list(self.sigma_keys.values())
        if self.ppGpp_key:
            self._bulk_keys.append(self.ppGpp_key)
        if self.crl_key:
            self._bulk_keys.append(self.crl_key)

    def ports_schema(self) -> Dict[str, Any]:
        # Minimal schemas; adapt to your stores as needed
        bulk_schema = {
            key: {"_default": 0, "_updater": "set", "_divider": "split"}
            for key in self._bulk_keys
        }
        global_schema = {
            "volume": {"_default": 1e-15, "_updater": "set", "_emit": False}  # liters
        }
        promoters_schema = {
            "ids": {"_default": [], "_updater": "set"},
            "sigma_of": {"_default": [], "_updater": "set"},
            "k_init": {"_default": [], "_updater": "set"},  # optional
        }
        transcription_schema = {
            "promoter_weights": {
                "_default": [],
                "_updater": "set",
                "_emit": self.emit_outputs,
            },
            "E_active": {
                "_default": 0.0,
                "_updater": "set",
                "_emit": self.emit_outputs,
            },
            "E_sigma": {"_default": {}, "_updater": "set", "_emit": self.emit_outputs},
        }
        return {
            "bulk": bulk_schema,
            "global": global_schema,
            "promoters": promoters_schema,
            "transcription": transcription_schema,
        }

    def calculate_frac_active(self, states: Dict[str, Any]) -> float:
        mode = self.frac_active_defaults.get("mode", "constant")
        if mode == "constant" or not self.ppGpp_key:
            return float(self.frac_active_defaults.get("constant", 1.0))

        # Hill-type ppGpp regulation
        hill = self.frac_active_defaults.get("hill", {})
        alpha = float(hill.get("alpha", 1.0))
        K = float(hill.get("K", 1.0))
        h = float(hill.get("h", 1.0))

        volume_L = float(states["global"]["volume"])
        ppGpp_count = float(states["bulk"].get(self.ppGpp_key, 0.0))
        ppGpp_conc = ppGpp_count / (AVOGADRO * volume_L + 1e-30)
        return 1.0 / (1.0 + alpha * (ppGpp_conc / (K + 1e-30)) ** h)

    def _sigma_allocation(
        self, E_active: float, states: Dict[str, Any]
    ) -> Dict[str, float]:
        volume_L = float(states["global"]["volume"])

        # Concentrations for sigma factors
        numerators: Dict[str, float] = {}
        denom = 1.0
        crl_present = False
        if self.crl_key is not None:
            crl_present = states["bulk"].get(self.crl_key, 0.0) > 0.0

        for sigma_name in self.sigma_names:
            sigma_key = self.sigma_keys[sigma_name]
            sigma_count = float(states["bulk"].get(sigma_key, 0.0))
            sigma_conc = sigma_count / (AVOGADRO * volume_L + 1e-30)
            Ka = float(self.Ka.get(sigma_name, 0.0))
            if (
                sigma_name.lower() in ("rpos", "σs", "sigmas")
                or sigma_name.lower() == "rpos"
            ):
                # Allow RpoS boost with Crl
                if crl_present:
                    Ka *= float(self.crl_boost)
            val = Ka * sigma_conc
            numerators[sigma_name] = val
            denom += val

        frac = {s: (numerators[s] / denom if denom > 0 else 0.0) for s in numerators}
        return {s: E_active * frac[s] for s in frac}

    def next_update(self, timestep: float, states: Dict[str, Any]) -> Dict[str, Any]:
        # Active RNAP pool
        E_total = float(states["bulk"].get(self.rnap_core_key, 0.0))
        frac_active = self.calculate_frac_active(states)
        E_active = E_total * max(0.0, min(1.0, frac_active))

        # Allocate to sigmas
        E_sigma = self._sigma_allocation(E_active, states)

        # Promoter weights
        prom_ids: List[str] = list(states["promoters"].get("ids", []))
        sigma_of: List[str] = list(states["promoters"].get("sigma_of", []))
        k_init: List[float] = list(states["promoters"].get("k_init", []))
        n_prom = len(prom_ids)
        if len(sigma_of) != n_prom:
            raise ValueError("promoters.sigma_of must be same length as promoters.ids")
        if not k_init or len(k_init) != n_prom:
            k_init = [1.0] * n_prom

        weights = np.zeros(n_prom, dtype=float)
        for i, sigma_name in enumerate(sigma_of):
            Ei = float(E_sigma.get(sigma_name, 0.0))
            weights[i] = float(k_init[i]) * Ei

        # Normalize to sum to 1 (if any non-zero), otherwise keep zeros
        total = float(weights.sum())
        if total > 0:
            weights /= total

        return {
            "transcription": {
                "promoter_weights": weights,
                "E_active": E_active,
                "E_sigma": E_sigma,
            }
        }
