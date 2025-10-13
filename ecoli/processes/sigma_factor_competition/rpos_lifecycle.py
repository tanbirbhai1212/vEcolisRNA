"""
RpoS_Lifecycle
Division-aware synthesis of RpoS via transcription, sRNA/Hfq-gated translation,
and stress-dependent stabilization. Uses a real nutrient molecule (default: GLC)
to derive a 0..1 nutrient proxy; optional 'nutrient_level' overrides it.
"""

from vivarium.core.process import Process


class RpoS_Lifecycle(Process):
    name = "RpoS_Lifecycle"

    defaults = {
        # Species IDs (override to fit your model)
        "rpos_protein_id": "RpoS",
        "rpos_mrna_id": "rpoS_mRNA",
        "hfq_id": "Hfq",
        # sRNA regulator keys in the "regulators" port (dimensionless 0..1)
        "srna_ids": {
            "ArcZ": "ArcZ_sRNA",
            "DsrA": "DsrA_sRNA",
            "RprA": "RprA_sRNA",
            "OxyS": "OxyS_sRNA",
            "CyaR": "CyaR_sRNA",
        },
        # Kinetics
        "k_tx_rpos": 0.02,  # transcription rate (mRNA/s)
        "tx_stress_fold": 2.0,  # fold increase in transcription at full stress
        "k_tl_rpos": 0.5,  # translation rate (prot/mRNA/s), scaled by gate
        "k_deg_rpos": 0.1,  # RpoS base degradation rate (1/s)
        "k_deg_mrna": 0.2,  # mRNA degradation rate (1/s)
        # Stress handling
        "stress_sensitivity": 3.0,  # fold stabilization of RpoS at full stress
        # Nutrient sensing via real molecule (e.g., external GLC)
        "nutrient_molecule_id": "GLC",
        "K_GLC": 0.1,  # characteristic concentration for half-nutrient
        # Gate clamp (numerical robustness)
        "min_gate": 0.0,
        "max_gate": 1.0,
    }

    def ports_schema(self):
        p = self.parameters
        return {
            "bulk": {
                p["rpos_protein_id"]: {
                    "_default": 100.0,
                    "_emit": True,
                    "_divider": "binomial_ecoli",
                },
                p["rpos_mrna_id"]: {
                    "_default": 0.0,
                    "_emit": True,
                    "_divider": "binomial_ecoli",
                },
                p["hfq_id"]: {
                    "_default": 200.0,
                    "_emit": False,
                    "_divider": "binomial_ecoli",
                },
            },
            "regulators": {
                p["srna_ids"]["ArcZ"]: {
                    "_default": 0.0,
                    "_emit": False,
                    "_divider": {"divider": "set_value", "config": {"value": 0.0}},
                },
                p["srna_ids"]["DsrA"]: {
                    "_default": 0.0,
                    "_emit": False,
                    "_divider": {"divider": "set_value", "config": {"value": 0.0}},
                },
                p["srna_ids"]["RprA"]: {
                    "_default": 0.0,
                    "_emit": False,
                    "_divider": {"divider": "set_value", "config": {"value": 0.0}},
                },
                p["srna_ids"]["OxyS"]: {
                    "_default": 0.0,
                    "_emit": False,
                    "_divider": {"divider": "set_value", "config": {"value": 0.0}},
                },
                p["srna_ids"]["CyaR"]: {
                    "_default": 0.0,
                    "_emit": False,
                    "_divider": {"divider": "set_value", "config": {"value": 0.0}},
                },
            },
            "environment": {
                p["nutrient_molecule_id"]: {"_default": 1.0, "_emit": True},
                # Optional 0..1 signal; if present, overrides nutrient proxy from molecule
                "nutrient_level": {"_default": None, "_emit": False},
            },
        }

    @staticmethod
    def _bool_from_count(x):
        try:
            return 1.0 if float(x) > 0.0 else 0.0
        except Exception:
            return 0.0

    def _rpos_gate(self, bulk, regulators):
        p = self.parameters
        hfq_ok = self._bool_from_count(bulk.get(p["hfq_id"], 0.0))
        # activators: any-of
        has_act = max(
            float(regulators.get(p["srna_ids"]["ArcZ"], 0.0)),
            float(regulators.get(p["srna_ids"]["DsrA"], 0.0)),
            float(regulators.get(p["srna_ids"]["RprA"], 0.0)),
        )
        # repressors: none-of
        no_rep = 1.0 - max(
            float(regulators.get(p["srna_ids"]["OxyS"], 0.0)),
            float(regulators.get(p["srna_ids"]["CyaR"], 0.0)),
        )
        gate = float(hfq_ok * has_act * max(0.0, min(1.0, no_rep)))
        # clamp
        gate = min(max(gate, p["min_gate"]), p["max_gate"])
        return gate

    def next_update(self, timestep, states):
        p = self.parameters

        protein_id = p["rpos_protein_id"]
        mrna_id = p["rpos_mrna_id"]
        nutrient_id = p["nutrient_molecule_id"]

        bulk = states["bulk"]
        regs = states.get("regulators", {})
        env = states["environment"]

        RpoS = float(bulk[protein_id])
        rpoS_mRNA = float(bulk[mrna_id])

        # Nutrient proxy (0..1): 1 = rich, 0 = starved
        provided_level = env.get("nutrient_level", None)
        if provided_level is not None:
            nutrient_proxy = max(0.0, min(1.0, float(provided_level)))
        else:
            glc_value = float(env.get(nutrient_id, 0.0))
            K = max(1e-12, float(p["K_GLC"]))
            nutrient_proxy = glc_value / (glc_value + K)

        # Stress-dependent stabilization and transcription scaling
        stress_factor = 1.0 + (1.0 - nutrient_proxy) * (p["stress_sensitivity"] - 1.0)
        tx_scale = 1.0 + (1.0 - nutrient_proxy) * (p["tx_stress_fold"] - 1.0)
        k_tx = p["k_tx_rpos"] * tx_scale

        # sRNA/Hfq gate modulates translation
        gate = self._rpos_gate(bulk, regs)
        k_tl_eff = p["k_tl_rpos"] * gate

        # Dynamics
        dmRNA = k_tx - p["k_deg_mrna"] * rpoS_mRNA
        dProt = (k_tl_eff * rpoS_mRNA) - (p["k_deg_rpos"] / stress_factor) * RpoS

        return {
            "bulk": {
                mrna_id: dmRNA * timestep,
                protein_id: dProt * timestep,
            }
        }
