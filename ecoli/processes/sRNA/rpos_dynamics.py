from vivarium.core.process import Process
import json


class RpoSModule(Process):
    name = "rpos_module"

    defaults = {
        "rules_path": "vecoli_rpos_logic_rules.json",
        "hill_k": 1.0,  # soft gate steepness for “graded” output
    }

    def __init__(self, config=None):
        super().__init__(config)
        with open(self.config["rules_path"]) as f:
            self.rules = json.load(f)
        self.inputs = [
            "ArcA~P",
            "CRP_cAMP",
            "MqsA",
            "OxyR",
            "ArcB/ArcA",
            "RcsB",
            "Low_temperature",
            "ppGpp",
            "Hfq",
        ]
        self.state_schema = {("signals", k): {"_default": 0.0} for k in self.inputs} | {
            ("gene", "rpoS_mRNA"): {"_default": 0.0},
            ("protein", "RpoS"): {"_default": 0.0},
        }

    def ports_schema(self):
        return {"cell": self.state_schema}

    def next_update(self, timestep, states):
        s = states["cell"]

        def b(var):  # treat any >0 as True
            return 1.0 if var > 0 else 0.0

        ctx = {k: b(s["signals"][k]) for k in self.inputs}
        # derived sRNAs
        ctx["ArcZ_sRNA"] = 1.0 if not ctx["ArcB/ArcA"] else 0.0
        ctx["RprA_sRNA"] = ctx["RcsB"]
        ctx["OxyS_sRNA"] = ctx["OxyR"]
        ctx["CyaR_sRNA"] = 1.0 if (ctx["CRP_cAMP"] and not ctx["ArcZ_sRNA"]) else 0.0
        ctx["DsrA_sRNA"] = 1.0 if (ctx["Low_temperature"] or ctx["ppGpp"]) else 0.0

        # transcription
        rpoS_tx = (
            1.0 if (ctx["CRP_cAMP"] and not (ctx["ArcA~P"] or ctx["MqsA"])) else 0.0
        )

        # translation gate
        activators = max(ctx["ArcZ_sRNA"], ctx["DsrA_sRNA"], ctx["RprA_sRNA"])
        repressors = max(ctx["OxyS_sRNA"], ctx["CyaR_sRNA"])
        gate = ctx["Hfq"] * activators * (1.0 - repressors) * rpoS_tx

        # soft-step to allow graded integration with rest of VEcoli
        k = self.config["hill_k"]
        rpos_rate = gate / (gate + k)

        return {
            "cell": {
                ("gene", "rpoS_mRNA"): rpoS_tx * timestep,  # simplistic accumulation
                ("protein", "RpoS"): rpos_rate * timestep,  # translate to RpoS
            }
        }
