"""
Promoter_Router
Assigns promoter initiation rates based on sigma factor allocation fractions.
"""

from vivarium.core.process import Process


class Promoter_Router(Process):
    name = "Promoter_Router"

    defaults = {
        "k_base": {"dps": 1.0, "katE": 1.0, "rmf": 1.0, "hpf": 1.0, "rrnB_P1": 5.0},
        "sigma_pref": {
            "dps": "S",
            "katE": "S",
            "rmf": "S",
            "hpf": "S",
            "rrnB_P1": "70",
        },
    }

    def ports_schema(self):
        return {
            "transcription": {
                "f_sigma70": {"_default": 0.9},
                "f_sigmaS": {"_default": 0.1},
                "promoter_initiation_rates": {"_default": {}, "_emit": True},
            }
        }

    def next_update(self, timestep, states):
        f70 = states["transcription"]["f_sigma70"]
        fS = states["transcription"]["f_sigmaS"]
        rates = {}

        for promoter, pref in self.parameters["sigma_pref"].items():
            base = self.parameters["k_base"][promoter]
            if pref == "70":
                rates[promoter] = base * f70
            elif pref == "S":
                rates[promoter] = base * fS

        return {"transcription": {"promoter_initiation_rates": rates}}
