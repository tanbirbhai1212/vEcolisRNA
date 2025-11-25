"""
Stringent Response Process - Sigma Factor Competition Model
Based on Mauri & Klumpp 2014 Figure 6
"""

import numpy as np
from scipy.integrate import odeint
from vivarium.core.process import Process


class StringentResponseProcess(Process):
    """
    Models RNAP redistribution during stringent response through sigma factor competition.

    Key mechanisms:
    1. ppGpp causes release of RNAP from rRNA promoters (increases E available)
    2. ppGpp upregulates σS and slightly downregulates σ70
    3. Sigma factors compete for core RNAP via mass-action binding
    4. Response factor R shows amplification of σS-dependent transcription
    """

    defaults = {
        # RNAP pools
        "RNAP_total": 12000.0,  # Total RNAP molecules

        # Sigma factor levels (vary with ppGpp)
        "sigma70_growth": 6000.0,  # σ70 during growth
        "sigma70_stress": 5000.0,  # σ70 during stress
        "sigmaS_growth": 300.0,  # σS during growth (low)
        "sigmaS_stress": 7000.0,  # σS during stress (high)

        # ppGpp response parameters
        "ppGpp_K": 1.0,  # Half-max for ppGpp effects
        "ppGpp_n": 3.0,  # Hill coefficient

        # rRNA allocation
        "RNAP_rRNA_growth": 4000.0,  # RNAP on rRNA during growth
        "RNAP_rRNA_stress": 500.0,  # RNAP on rRNA during stress

        # Binding affinities (equilibrium dissociation constants in nM-equivalent)
        "Kd_sigma70": 100.0,  # Affinity of σ70 for core RNAP
        "Kd_sigmaS": 300.0,  # Affinity of σS for core RNAP (weaker)

        # Kinetic rates for holoenzyme formation/dissociation
        "k_on": 10.0,  # Association rate constant (1/s/nM-equiv)
        "k_off_70": 1000.0,  # Dissociation rate for σ70 (1/s)
        "k_off_S": 3000.0,  # Dissociation rate for σS (1/s)

        # Simulation
        "time_step": 0.1,
    }

    def __init__(self, parameters=None):
        super().__init__(parameters)

    def ports_schema(self):
        return {
            "bulk": {
                "ppGpp": {"_default": 0.1, "_emit": True, "_updater": "set"},
            },
            "sigma_state": {
                "sigma70": {
                    "_default": float(self.parameters["sigma70_growth"]),
                    "_emit": True,
                    "_updater": "set",
                },
                "sigmaS": {
                    "_default": float(self.parameters["sigmaS_growth"]),
                    "_emit": True,
                    "_updater": "set",
                },
            },
            "rnap_state": {
                # Dynamic state variables (use accumulate for ODE integration)
                "E_free": {"_default": 0.0, "_emit": True, "_updater": "accumulate"},
                "E_sigma70": {"_default": 0.0, "_emit": True, "_updater": "accumulate"},
                "E_sigmaS": {"_default": 0.0, "_emit": True, "_updater": "accumulate"},

                # Computed/derived values (set each timestep)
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
                "E_available": {"_default": 0.0, "_emit": True, "_updater": "set"},
                "f_sigma70": {"_default": 0.0, "_emit": True, "_updater": "set"},
                "f_sigmaS": {"_default": 0.0, "_emit": True, "_updater": "set"},
                "response_sigmaS": {"_default": 1.0, "_emit": True, "_updater": "set"},
            },
        }

    def _ppgpp_response(self, ppGpp):
        """Calculate ppGpp-dependent changes in sigma factors and rRNA allocation."""
        p = self.parameters

        # Hill function for ppGpp response
        ppgpp_frac = (ppGpp ** p["ppGpp_n"]) / (ppGpp ** p["ppGpp_n"] + p["ppGpp_K"] ** p["ppGpp_n"])

        # σS increases dramatically with ppGpp (stress induction)
        sigmaS = p["sigmaS_growth"] + (p["sigmaS_stress"] - p["sigmaS_growth"]) * ppgpp_frac

        # σ70 decreases slightly with ppGpp
        sigma70 = p["sigma70_growth"] - (p["sigma70_growth"] - p["sigma70_stress"]) * ppgpp_frac

        # RNAP released from rRNA with ppGpp
        RNAP_rRNA = p["RNAP_rRNA_growth"] - (p["RNAP_rRNA_growth"] - p["RNAP_rRNA_stress"]) * ppgpp_frac

        return float(sigma70), float(sigmaS), float(RNAP_rRNA)

    def _rnap_dynamics(self, y, t, sigma70, sigmaS, E_available):
        """
        ODE system for sigma-RNAP binding dynamics.

        Reactions:
        E_free + σ70 <--> E·σ70  (with rates k_on*[E]*[σ70] and k_off_70*[E·σ70])
        E_free + σS  <--> E·σS   (with rates k_on*[E]*[σS] and k_off_S*[E·σS])

        Conservation: E_free + E·σ70 + E·σS = E_available
        """
        p = self.parameters
        E_free, E_70, E_S = np.maximum(y, 0.0)

        # Free sigma not bound to RNAP
        sigma70_free = max(0.0, sigma70 - E_70)
        sigmaS_free = max(0.0, sigmaS - E_S)

        # Mass-action kinetics
        # Rates scaled by 1e-3 to convert from molecular counts to concentration-like units
        dE_free = (
                p["k_off_70"] * E_70
                - p["k_on"] * E_free * sigma70_free / 1000.0
                + p["k_off_S"] * E_S
                - p["k_on"] * E_free * sigmaS_free / 1000.0
        )

        dE_70 = p["k_on"] * E_free * sigma70_free / 1000.0 - p["k_off_70"] * E_70

        dE_S = p["k_on"] * E_free * sigmaS_free / 1000.0 - p["k_off_S"] * E_S

        return [dE_free, dE_70, dE_S]

    def _equilibrium_allocation(self, E_available, sigma70, sigmaS):
        """
        Compute equilibrium allocation of RNAP to sigma factors.
        Uses mass-action equilibrium: [E·σi] = [E_free] * [σi_free] / Kd_i
        """
        p = self.parameters
        Kd70 = p["Kd_sigma70"]
        KdS = p["Kd_sigmaS"]

        # At equilibrium:
        # E_free * (1 + σ70/Kd70 + σS/KdS) = E_available
        denom = 1.0 + sigma70 / Kd70 + sigmaS / KdS
        E_free = E_available / denom
        E_70 = E_free * sigma70 / Kd70
        E_S = E_free * sigmaS / KdS

        return float(E_free), float(E_70), float(E_S)

    def _calculate_response_factor(self, E_available, sigma70, sigmaS):
        """
        Calculate response factor R = d(ln E·σS) / d(ln E).

        At equilibrium: E·σS = E * (σS/KdS) / (1 + σ70/Kd70 + σS/KdS)

        Taking derivative: R = 1 + (σ70/Kd70) / (1 + σ70/Kd70 + σS/KdS)

        R > 1 in competition region, showing amplification.
        """
        p = self.parameters
        Kd70 = p["Kd_sigma70"]
        KdS = p["Kd_sigmaS"]

        if E_available <= 0:
            return 0.0

        denom = 1.0 + sigma70 / Kd70 + sigmaS / KdS

        # Response factor from analytical derivative
        R = 1.0 + (sigma70 / Kd70) / denom

        return float(np.clip(R, 0.0, 3.0))

    def next_update(self, timestep, states):
        p = self.parameters

        # Get current state
        ppGpp = float(states["bulk"]["ppGpp"])
        RNAP_total = float(states["rnap_state"]["RNAP_total"])

        # Calculate ppGpp-dependent effects
        sigma70, sigmaS, RNAP_rRNA = self._ppgpp_response(ppGpp)

        # Available RNAP for mRNA promoters (after rRNA sequestration)
        E_available = max(0.0, RNAP_total - RNAP_rRNA)

        # Current holoenzyme states
        E_free_curr = float(states["rnap_state"]["E_free"])
        E_70_curr = float(states["rnap_state"]["E_sigma70"])
        E_S_curr = float(states["rnap_state"]["E_sigmaS"])

        # Initialize from equilibrium if starting from zero
        if E_free_curr == 0.0 and E_70_curr == 0.0 and E_S_curr == 0.0:
            E_free_init, E_70_init, E_S_init = self._equilibrium_allocation(
                E_available, sigma70, sigmaS
            )
        else:
            E_free_init = E_free_curr
            E_70_init = E_70_curr
            E_S_init = E_S_curr

        # Integrate ODEs over timestep
        y0 = np.array([E_free_init, E_70_init, E_S_init])
        t = np.array([0.0, float(timestep)])

        solution = odeint(
            self._rnap_dynamics,
            y0,
            t,
            args=(sigma70, sigmaS, E_available),
        )

        E_free_final, E_70_final, E_S_final = solution[-1]

        # Enforce conservation (rescale if numerical drift occurs)
        total = E_free_final + E_70_final + E_S_final
        if total > 0 and abs(total - E_available) > 0.01 * E_available:
            scale = E_available / total
            E_free_final *= scale
            E_70_final *= scale
            E_S_final *= scale

        # Compute deltas for accumulate updater
        delta_E_free = E_free_final - E_free_init
        delta_E_70 = E_70_final - E_70_init
        delta_E_S = E_S_final - E_S_init

        # Calculate fractions and response factor
        f_70 = E_70_final / E_available if E_available > 0 else 0.0
        f_S = E_S_final / E_available if E_available > 0 else 0.0
        R = self._calculate_response_factor(E_available, sigma70, sigmaS)

        return {
            "sigma_state": {
                "sigma70": sigma70,
                "sigmaS": sigmaS,
            },
            "rnap_state": {
                "RNAP_rRNA": RNAP_rRNA,
                "E_available": E_available,
                "E_free": delta_E_free,
                "E_sigma70": delta_E_70,
                "E_sigmaS": delta_E_S,
                "f_sigma70": f_70,
                "f_sigmaS": f_S,
                "response_sigmaS": R,
            },
        }

    def get_time_step(self, state):
        return float(self.parameters["time_step"])