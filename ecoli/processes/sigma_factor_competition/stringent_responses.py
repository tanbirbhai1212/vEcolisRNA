"""
Stringent Response Process for vEcoli
-------------------------------------
Implements RNAP reallocation and σ-factor competition (RpoD vs RpoS)
triggered by ppGpp accumulation, following the quasi-equilibrium
sigma competition model of Mauri & Klumpp (2014).

Process name: "ecoli-stringent-response"
"""

import numpy as np
from scipy.integrate import odeint
from vivarium.core.process import Process

# Register process
NAME = "ecoli-stringent-response"

# Default topology
TOPOLOGY = {
    "bulk": ("bulk",),
    "global": ("global",),
    "ppgpp": ("ppgpp",),
    "sigma_state": ("sigma_state",),
    "rnap_state": ("rnap_state",),
}


class StringentResponseProcess(Process):
    """RNAP redistribution under stringent response and sigma competition."""

    defaults = {
        # Competition parameters (relative Kd scale is sufficient)
        "Kd_sigma70": 1.0,        # affinity RNAP-σ70 (smaller = stronger binding)
        "Kd_sigmaS": 3.0,         # affinity RNAP-σS

        # Kinetic rates for binding/unbinding (ODE dynamics)
        # Pick rates that relax quickly so panels show near-equilibrium curves.
        "k_bind_sigma70": 20.0,   # 1/s
        "k_bind_sigmaS": 10.0,    # 1/s
        "k_unbind_sigma70": 20.0, # 1/s
        "k_unbind_sigmaS": 30.0,  # 1/s

        # Baseline sigma pools (used when ppGpp ≈ 0)
        "sigma70_init": 6000.0,
        "sigmaS_init": 800.0,

        # RNAP pools (molecules)
        "RNAP_total": 12000.0,

        # rRNA sequestration in growth vs stringent (molecules)
        "RNAP_rRNA_growth": 4000.0,
        "RNAP_rRNA_stringent": 500.0,

        # ppGpp → sequestration interpolation (smooth switch)
        "ppGpp_threshold": 1.0,     # midpoint (a.u.)
        "ppGpp_sensitivity": 2.0,   # slope

        # ppGpp → sigma-pool coupling (to reproduce panels)
        # σS increases with ppGpp (growth→stress); σ70 slightly decreases.
        "sigmaS_low": 300.0,
        "sigmaS_high": 7000.0,
        "k_sS": 2.5,
        "theta_sS": 1.0,

        "sigma70_base": 6000.0,
        "sigma70_drop": 0.20,       # fractional drop at high ppGpp (0..1)
        "k_s70": 2.0,
        "theta_s70": 1.0,

        # Reference E values (for panel markers Eg, Es)
        "E_growth_ref": 10000.0,
        "E_stress_ref": 8000.0,

        # Small delta for instantaneous response factor
        "response_dE": 1.0,

        # Simulation
        "time_step": 1.0,
    }

    def __init__(self, parameters=None):
        super().__init__(parameters)

    # ---------------------------- schemas ---------------------------- #
    def ports_schema(self):
        schema = {
            "bulk": {
                "ppGpp": {"_default": 0.1, "_emit": True, "_updater": "set"},
            },
            "sigma_state": {
                # We will overwrite these each step based on ppGpp coupling.
                "sigma70": {
                    "_default": float(self.parameters["sigma70_init"]),
                    "_emit": True,
                    "_updater": "set",
                },
                "sigmaS": {
                    "_default": float(self.parameters["sigmaS_init"]),
                    "_emit": True,
                    "_updater": "set",
                },
            },
            "rnap_state": {
                # ODE-integrated states (accumulate)
                "E_free": {"_default": 0.0, "_emit": True, "_updater": "accumulate"},
                "E_sigma70": {"_default": 0.0, "_emit": True, "_updater": "accumulate"},
                "E_sigmaS": {"_default": 0.0, "_emit": True, "_updater": "accumulate"},
                # Pools and bookkeeping
                "RNAP_total": {
                    "_default": float(self.parameters["RNAP_total"]),
                    "_emit": True,
                    "_updater": "set",
                },
                "RNAP_rRNA": {
                    "_default": float(self.parameters["RNAP_rRNA_growth"]),
                    "_emit": True,
                    "_updater": "set",
                },
                "E_available": {  # helpful for direct plotting and panel C
                    "_default": 0.0,
                    "_emit": True,
                    "_updater": "set",
                },
                # Convenience outputs for analysis
                "f_sigma70": {"_default": 0.0, "_emit": True, "_updater": "set"},
                "f_sigmaS": {"_default": 0.0, "_emit": True, "_updater": "set"},
                "response_sigmaS": {"_default": 1.0, "_emit": True, "_updater": "set"},
            },
        }
        return schema

    # ---------------------------- helpers ---------------------------- #
    @staticmethod
    def _sigmoid(x, k, theta):
        return 1.0 / (1.0 + np.exp(-float(k) * (float(x) - float(theta))))

    def _sigma_from_ppgpp(self, pp):
        """Map ppGpp to effective sigma pools."""
        p = self.parameters
        # σS rises with ppGpp
        fracS = self._sigmoid(pp, p["k_sS"], p["theta_sS"])
        sigmaS = p["sigmaS_low"] + (p["sigmaS_high"] - p["sigmaS_low"]) * fracS
        # σ70 slightly drops with ppGpp
        frac70 = self._sigmoid(pp, p["k_s70"], p["theta_s70"])
        sigma70 = p["sigma70_base"] * (1.0 - p["sigma70_drop"] * frac70)
        # Keep non-negative
        return max(0.0, float(sigma70)), max(0.0, float(sigmaS))

    def _rnap_rrna_allocation(self, ppGpp_conc: float) -> float:
        """RNAP molecules sequestered into rRNA transcription as a smooth function of ppGpp."""
        p = self.parameters
        x = float(ppGpp_conc)
        s = float(p["ppGpp_sensitivity"])
        th = float(p["ppGpp_threshold"])
        frac_stringent = 1.0 / (1.0 + np.exp(-s * (x - th)))
        return (1 - frac_stringent) * float(p["RNAP_rRNA_growth"]) + frac_stringent * float(
            p["RNAP_rRNA_stringent"]
        )

    def _rnap_derivatives(self, y, t, sigma70, sigmaS, E_available, p):
        """ODE system for RNAP–sigma binding dynamics."""
        E_free, E70, ES = y
        # Clamp
        E_free = max(0.0, E_free); E70 = max(0.0, E70); ES = max(0.0, ES)
        sigma70 = max(0.0, sigma70); sigmaS = max(0.0, sigmaS)

        dE_free_dt = (
            -p["k_bind_sigma70"] * E_free * sigma70 / 1000.0
            + p["k_unbind_sigma70"] * E70
            -p["k_bind_sigmaS"] * E_free * sigmaS / 1000.0
            + p["k_unbind_sigmaS"] * ES
        )
        dE70_dt = p["k_bind_sigma70"] * E_free * sigma70 / 1000.0 - p["k_unbind_sigma70"] * E70
        dES_dt = p["k_bind_sigmaS"] * E_free * sigmaS / 1000.0 - p["k_unbind_sigmaS"] * ES
        return [dE_free_dt, dE70_dt, dES_dt]

    @staticmethod
    def _allocate_sigma_equilibrium(E_available: float, sigma70: float, sigmaS: float, Kd70: float, KdS: float):
        """Closed-form equilibrium allocation used for initialization and response estimation."""
        E = max(0.0, float(E_available))
        denom = 1.0 + (float(sigma70) / max(Kd70, 1e-12)) + (float(sigmaS) / max(KdS, 1e-12))
        E_free = E / max(denom, 1e-12)
        E70 = E_free * (float(sigma70) / max(Kd70, 1e-12))
        ES = E_free * (float(sigmaS) / max(KdS, 1e-12))
        return E_free, E70, ES

    def _instant_response(self, E: float, sigma70: float, sigmaS: float) -> float:
        """Approximate R = d ln(E·σS)/d ln(E) around current state using equilibrium allocation."""
        p = self.parameters
        dE = max(1e-6, float(p["response_dE"]))
        _, _, ES_lo = self._allocate_sigma_equilibrium(max(E - dE, 1e-9), sigma70, sigmaS, p["Kd_sigma70"], p["Kd_sigmaS"])
        _, _, ES_hi = self._allocate_sigma_equilibrium(E + dE, sigma70, sigmaS, p["Kd_sigma70"], p["Kd_sigmaS"])
        if E <= 0 or ES_lo <= 0 or ES_hi <= 0:
            return 0.0
        dlnES = np.log(ES_hi) - np.log(ES_lo)
        dlnE = np.log(E + dE) - np.log(max(E - dE, 1e-9))
        return float(dlnES / dlnE) if dlnE != 0 else 0.0

    # ---------------------------- engine API ---------------------------- #
    def update_condition(self, timestep, states) -> bool:
        return True

    def next_update(self, timestep, states):
        p = self.parameters

        # Inputs
        ppGpp = states["bulk"]["ppGpp"]
        RNAP_total = states["rnap_state"]["RNAP_total"]

        # Couple sigma pools to ppGpp each step to follow growth→stress path
        sigma70_eff, sigmaS_eff = self._sigma_from_ppgpp(ppGpp)

        # E available to mRNA promoters (paper's E)
        RNAP_rRNA = self._rnap_rrna_allocation(ppGpp)
        E_available = max(float(RNAP_total) - float(RNAP_rRNA), 0.0)

        # Current RNAP states (for accumulate updater)
        E_free_current = states["rnap_state"]["E_free"]
        E70_current = states["rnap_state"]["E_sigma70"]
        ES_current = states["rnap_state"]["E_sigmaS"]

        # Initialize from equilibrium if starting from zero (fast start)
        if E_free_current == 0.0 and E70_current == 0.0 and ES_current == 0.0:
            E_free_init, E70_init, ES_init = self._allocate_sigma_equilibrium(
                E_available, sigma70_eff, sigmaS_eff, p["Kd_sigma70"], p["Kd_sigmaS"]
            )
        else:
            E_free_init = E_free_current
            E70_init = E70_current
            ES_init = ES_current

        # Integrate RNAP–sigma ODEs over this timestep (odeint)
        y0 = np.array([E_free_init, E70_init, ES_init], dtype=float)
        tvec = np.array([0.0, float(timestep)], dtype=float)
        sol = odeint(
            self._rnap_derivatives,
            y0,
            tvec,
            args=(sigma70_eff, sigmaS_eff, E_available, p),
            mxstep=5000,
        )
        E_free_final, E70_final, ES_final = [float(v) for v in sol[-1]]

        # Enforce conservation to E_available (rescale small drifts)
        total_E = E_free_final + E70_final + ES_final
        if total_E > 0 and abs(total_E - E_available) > 1e-6:
            scale = E_available / total_E
            E_free_final *= scale; E70_final *= scale; ES_final *= scale

        # Deltas for accumulate updater
        delta_E_free = E_free_final - E_free_init
        delta_E70 = E70_final - E70_init
        delta_ES = ES_final - ES_init

        # Fractions and instantaneous response (for panel C)
        f70 = 0.0 if E_available <= 0 else E70_final / E_available
        fS = 0.0 if E_available <= 0 else ES_final / E_available
        respS = self._instant_response(E_available, sigma70_eff, sigmaS_eff)

        # Emit: we also set sigma_state to the coupled effective values
        return {
            "sigma_state": {
                "sigma70": sigma70_eff,
                "sigmaS": sigmaS_eff,
            },
            "rnap_state": {
                "RNAP_rRNA": RNAP_rRNA,
                "E_available": E_available,
                "E_free": delta_E_free,
                "E_sigma70": delta_E70,
                "E_sigmaS": delta_ES,
                "f_sigma70": f70,
                "f_sigmaS": fS,
                "response_sigmaS": respS,
            },
        }

    def calculate_derivatives(self, timestep, states):
        # ODEs are handled in next_update
        return {}

    def get_time_step(self, state):
        return float(self.parameters["time_step"])
