"""
RNAP_Sigma_Competition
Quasi-equilibrium competition of sigma factors (RpoD = σ70, RpoS = σS) for a
limited RNAP core pool during entry into stationary phase under nutrient stress.

Core model (quasi-equilibrium mass action):
  E_free = E_tot / (1 + Σ_i (S_i / Kd_i) + Σ_k (C_k / Kd_k))
  E·σ_i  = E_free * (S_i / Kd_i)
  f_i    = (E·σ_i) / E_tot

- E_tot: total RNAP core enzyme (constant within this process)
- S_i: available pool of sigma i (read from bulk)
- Kd_i: dissociation constant of sigma i to core (parameters)
- C_k/Kd_k: optional additional competitors for core (default none)

Notes aligned with the competition framework:
- Relative holoenzyme allocation among sigmas depends on the ratios S_i/Kd_i.
- Additional competitors reduce E_free and bound fractions uniformly in the
  denominator; they do not change the relative split between sigmas unless
  their pools/affinities are stress-dependent.
- This process only allocates RNAP; it does not change sigma abundances.

Optional stress coupling (off by default):
- A nutrient proxy ν ∈ [0,1] is derived from an environment molecule (default: GLC)
  or directly from `nutrient_level`. Stress s = 1 - ν.
- Effective affinities may be modulated by stress via per-sigma factors α_i:
    Kd_i,eff = Kd_i / (1 + α_i * s)     # α_i > 0 increases affinity under stress
  Typical use: α_RpoS > 0 (favor σS under stress), α_RpoD = 0 (or >0 to disfavor σ70
  by using Kd_i,eff = Kd_i * (1 + β_i * s) if you prefer the opposite direction).

This implementation keeps two named sigmas for compatibility with downstream
outputs and tests:
  - RpoD (σ70): outputs keys E_sigma70, f_sigma70
  - RpoS (σS):  outputs keys E_sigmaS,  f_sigmaS
"""

from vivarium.core.process import Process


class RNAP_Sigma_Allocator(Process):
    name = "RNAP_Sigma_Allocator"

    defaults = {
        # Total RNAP core (consistent units with sigma pools)
        # TODO derive this value from simulation state
        "RNAP_total": 11400.0,
        # Sigma species IDs in bulk
        "rpoD_id": "RpoD",  # σ70
        "rpoS_id": "RpoS",  # σS
        # Baseline dissociation constants (same units as sigma pools)
        "Kd_RpoD": 1.0,
        "Kd_RpoS": 20.0,
        # Optional additional competitors (id -> Kd). Pools read from "competitors" port.
        # Example: {"DNA_ns": 5.0} to model non-specific DNA binding.
        "competitor_Kd": {},
        # Stress coupling (set per-sigma modulation; 0 disables)
        # Kd_eff = Kd / (1 + alpha_sigma * stress) with stress = 1 - nutrient_proxy
        "alpha_affinity": {
            "RpoD": 0.0,  # typically 0 (no change for σ70), or use an alternate rule if desired
            "RpoS": 0.0,  # set >0 to favor σS under stress
        },
        # Nutrient signal -> proxy mapping (optional)
        "nutrient_molecule_id": "GLC",
        "K_GLC": 0.1,  # half-saturation for nutrient proxy ν = [GLC]/([GLC]+K_GLC)
    }

    def ports_schema(self):
        p = self.parameters

        # Build competitor port schema dynamically from competitor_Kd keys
        competitors_schema = {}
        for comp_id in p["competitor_Kd"].keys():
            competitors_schema[comp_id] = {"_default": 0.0, "_emit": False}

        return {
            "bulk": {
                p["rpoD_id"]: {
                    "_default": 1000.0,
                    "_emit": True,
                    "_divider": "binomial_ecoli",
                },
                p["rpoS_id"]: {
                    "_default": 100.0,
                    "_emit": True,
                    "_divider": "binomial_ecoli",
                },
            },
            # TODO look for downstream signals that are in stationary phase(genes and proteins) or functions
            "environment": {
                p["nutrient_molecule_id"]: {"_default": 1.0, "_emit": True},
                # Optional override (0..1): 1 = rich, 0 = starved
                "nutrient_level": {"_default": None, "_emit": False},
            },
            "competitors": competitors_schema,
            "rnap": {
                "E_free": {"_default": 0.0, "_emit": True, "_updater": "set"},
                "E_sigma70": {"_default": 0.0, "_emit": True, "_updater": "set"},
                "E_sigmaS": {"_default": 0.0, "_emit": True, "_updater": "set"},
            },
            "transcription": {
                "f_sigma70": {"_default": 0.0, "_emit": True, "_updater": "set"},
                "f_sigmaS": {"_default": 0.0, "_emit": True, "_updater": "set"},
            },
        }

    @staticmethod
    def _nutrient_proxy_from_env(x, K):
        K = max(1e-12, float(K))
        return x / (x + K)

    def _effective_Kd(self, base_Kd, alpha, stress):
        # Kd_eff = base_Kd / (1 + alpha * stress); alpha>=0 strengthens affinity under stress

        denom = 1.0 + max(0.0, alpha) * max(0.0, stress)
        Kd_eff = base_Kd / max(denom, 1e-12)
        return max(Kd_eff, 1e-12)

    def next_update(self, timestep, states):
        p = self.parameters

        # Pools
        S_D = states["bulk"][p["rpoD_id"]]  # σ70
        S_S = states["bulk"][p["rpoS_id"]]  # σS
        # TODO the value stress should be continious between 0 and 1 depending on the nutrient level
        # Nutrient → stress (optional)
        env = states["environment"]
        provided_level = env.get("nutrient_level")
        if provided_level is not None:
            nutrient_proxy = max(0.0, min(1.0, float(provided_level)))
        else:
            nutrient_proxy = self._nutrient_proxy_from_env(
                env.get(p["nutrient_molecule_id"], 0.0), p["K_GLC"]
            )
        stress = 1.0 - nutrient_proxy  # 0=rich, 1=starved

        # oxidative stress

        # Effective affinities (paper-consistent: allocation ∝ S_i/Kd_i,eff)
        KdD_eff = self._effective_Kd(
            p["Kd_RpoD"], p["alpha_affinity"].get("RpoD", 0.0), stress
        )
        KdS_eff = self._effective_Kd(
            p["Kd_RpoS"], p["alpha_affinity"].get("RpoS", 0.0), stress
        )

        # Optional additional competitors (reduce E_free but keep relative split among sigmas)
        comp_sum = 0.0
        comp_store = states.get("competitors", {})
        for comp_id, Kd_comp in p["competitor_Kd"].items():
            pool = float(comp_store.get(comp_id, 0.0))
            Kd_c = max(float(Kd_comp), 1e-12)
            comp_sum += pool / Kd_c

        # Quasi-equilibrium allocation
        E_tot = float(p["RNAP_total"])
        denom = 1.0 + (S_D / KdD_eff) + (S_S / KdS_eff) + comp_sum
        E_free = E_tot / max(denom, 1e-12)

        E_sigma70 = E_free * (S_D / KdD_eff)
        E_sigmaS = E_free * (S_S / KdS_eff)

        # Fractions of total RNAP
        f_sigma70 = E_sigma70 / E_tot
        f_sigmaS = E_sigmaS / E_tot

        # Set-style updates ensure conservation each step (no accumulation drift)
        return {
            "rnap": {
                "E_free": E_free,
                "E_sigma70": E_sigma70,
                "E_sigmaS": E_sigmaS,
            },
            "transcription": {
                "f_sigma70": f_sigma70,
                "f_sigmaS": f_sigmaS,
            },
        }
