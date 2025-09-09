# Minimal, self-contained vEcoli-style Process for sRNA regulation

# Ports (see TOPOLOGY mapping below):
#   signals  → ("cell","signals")                 # inputs from other modules
#   srna_state → ("reg","srna_state")             # which sRNAs are ON (0/1)
#   gates    → ("reg","translation_gates")        # e.g., {'rpoS_5UTR': 0/1}
#   decay    → ("reg","decay_multipliers")        # per-gene decay multipliers
#
# Drop this file in: ecoli/processes/srna_core.py
# Add to process_registry and include "ecoli-srna-core" in your config JSON.


from vivarium.core.process import Process
from ecoli.library.parameters import param_store
from ecoli.processes.registries import topology_registry

NAME = "ecoli-srna-core"
TOPOLOGY = {
    "signals": ("cell", "signals"),
    "srna_state": ("reg", "srna_state"),
    "gates": ("reg", "translation_gates"),
    "decay": ("reg", "decay_multipliers"),
}
topology_registry.register(NAME, TOPOLOGY)


class SRNACore(Process):
    name = NAME

    # Keep a couple of knobs in param_store so you can tune without editing code
    defaults = {
        # logic inputs expected on the 'signals' store
        "signal_keys": [
            "ArcA~P",  # anaerobic repressor (ArcA-P)
            "ArcB/ArcA",  # aerobiosis/anaerobiosis switch (for ArcZ rule)
            "CRP_cAMP",  # carbon status
            "RcsB",  # envelope/osmolarity
            "OxyR",  # oxidative stress
            "ppGpp",  # stringent response
            "Low_temperature",  # low-temp flag
            "Hfq",  # RNA chaperone (cofactor)
            "MqsA",  # optional rpoS transcription repressor
            "PhoP",  # optional for MgrR
        ],
        # multipliers for decay/protection when an edge is active
        "RNaseE_multiplier": param_store.get(("srna_core", "RNaseE_multiplier"), 5.0),
        "RNaseIII_multiplier": param_store.get(
            ("srna_core", "RNaseIII_multiplier"), 5.0
        ),
        "protection_multiplier": param_store.get(
            ("srna_core", "protection_multiplier"), 0.5
        ),
    }

    def __init__(self, parameters=None):
        super().__init__(parameters)

        # Short names for readability
        self.sig = self.parameters["signal_keys"]
        self.kE = float(self.parameters["RNaseE_multiplier"])
        self.kIII = float(self.parameters["RNaseIII_multiplier"])
        self.kprot = float(self.parameters["protection_multiplier"])

        # rpoS translation gate requires Hfq + (ArcZ|DsrA|RprA) and NOT (OxyS|CyaR)
        # Example decay edges: MicA -| ompA, MgrR -| eptB; OxyS/CyaR -| rpoS (RNaseE)
        self.srnas = [
            "ArcZ_sRNA",
            "DsrA_sRNA",
            "RprA_sRNA",
            "OxyS_sRNA",
            "CyaR_sRNA",
            "MgrR_sRNA",
            "MicA_sRNA",
        ]
        self.decay_targets = ["rpoS", "ompA", "eptB"]

    def ports_schema(self):
        # signals: simple scalars (0/1 or continuous)
        signals_schema = {
            k: {"_default": 0.0, "_updater": "set", "_emit": True} for k in self.sig
        }
        # default basal Hfq = 1.0
        signals_schema["Hfq"] = {"_default": 1.0, "_updater": "set", "_emit": True}

        # sRNA ON/OFF state
        srna_defaults = {k: 0.0 for k in self.srnas}

        # one gate for now; we can add more (e.g., other UTRs)
        gates_defaults = {"rpoS_5UTR": 0.0}

        # per-gene decay multipliers (start at 1.0)
        decay_defaults = {g: 1.0 for g in self.decay_targets}

        return {
            "signals": signals_schema,
            "srna_state": {"_default": srna_defaults, "_updater": "set", "_emit": True},
            "gates": {"_default": gates_defaults, "_updater": "set", "_emit": True},
            "decay": {"_default": decay_defaults, "_updater": "set", "_emit": True},
        }

    # ───────────────────────────── helpers ────────────────────────────
    @staticmethod
    def _b(x):
        """treat any positive value as True."""
        return 1.0 if (x is not None and float(x) > 0.0) else 0.0

    def _srna_logic(self, s):
        """
        Compute sRNA ON/OFF from signals.
        Rules (canonical):
          ArcZ  = NOT (ArcB/ArcA)               # aerobiosis
          RprA  = RcsB                          # osmotic/envelope stress
          OxyS  = OxyR                          # oxidative stress
          CyaR  = CRP_cAMP AND NOT ArcZ
          DsrA  = Low_temperature OR ppGpp
          MicA  = 0 by default (set via signals if you wish)
          MgrR  = PhoP                           # Mg2+ limitation (optional)
        """
        ArcZ = 1.0 - self._b(s.get("ArcB/ArcA"))
        RprA = self._b(s.get("RcsB"))
        OxyS = self._b(s.get("OxyR"))
        CyaR = self._b(s.get("CRP_cAMP")) * (1.0 - ArcZ)
        DsrA = max(self._b(s.get("Low_temperature")), self._b(s.get("ppGpp")))
        MicA = 0.0  # leave OFF unless you add a switch
        MgrR = self._b(s.get("PhoP"))

        return {
            "ArcZ_sRNA": ArcZ,
            "RprA_sRNA": RprA,
            "OxyS_sRNA": OxyS,
            "CyaR_sRNA": CyaR,
            "DsrA_sRNA": DsrA,
            "MicA_sRNA": MicA,
            "MgrR_sRNA": MgrR,
        }

    def _rpos_gate(self, s, sr):
        """rpoS 5′UTR gate: requires Hfq; activator any-of; none of repressors."""
        hfq_ok = self._b(s.get("Hfq"))
        has_act = max(sr["ArcZ_sRNA"], sr["DsrA_sRNA"], sr["RprA_sRNA"])
        no_rep = 1.0 - max(sr["OxyS_sRNA"], sr["CyaR_sRNA"])
        return float(hfq_ok * has_act * no_rep)

    def _decay_multipliers(self, s, sr):
        """
        Build per-gene decay multipliers using simple products:
          - RNaseE recruitment by repressors: multiply by kE (>1)
          - Protection/RBS exposure by activators: multiply by kprot (<1)
        """
        hfq_ok = self._b(s.get("Hfq"))

        # rpoS: repressors OxyS, CyaR (RNaseE); activators ArcZ/DsrA/RprA (protection)
        k_rpos = 1.0
        if hfq_ok and (sr["OxyS_sRNA"] > 0 or sr["CyaR_sRNA"] > 0):
            k_rpos *= self.kE
        if hfq_ok and max(sr["ArcZ_sRNA"], sr["DsrA_sRNA"], sr["RprA_sRNA"]) > 0:
            k_rpos *= self.kprot

        # ompA: MicA recruits RNase E
        k_ompA = self.kE if (hfq_ok and sr["MicA_sRNA"] > 0) else 1.0

        # eptB: MgrR recruits RNase E
        k_eptB = self.kE if (hfq_ok and sr["MgrR_sRNA"] > 0) else 1.0

        return {"rpoS": float(k_rpos), "ompA": float(k_ompA), "eptB": float(k_eptB)}

    # ───────────────────────────── step ────────────────────────────────
    def next_update(self, timestep, states):
        sig = states["signals"]
        # 1) sRNA ON/OFF
        sr = self._srna_logic(sig)

        # 2) translation gate(s)
        gate = {"rpoS_5UTR": self._rpos_gate(sig, sr)}

        # 3) decay multipliers
        decay = self._decay_multipliers(sig, sr)

        return {
            "srna_state": sr,
            "gates": gate,
            "decay": decay,
        }
