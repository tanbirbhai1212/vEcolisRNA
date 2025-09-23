from vivarium.core.process import Process
from ecoli.processes.registries import topology_registry

NAME = "srna-regulation"
TOPOLOGY = {
    "bulk": ("bulk",),  # molecular bulk counts
    "RNAs": ("unique", "RNA"),  # individual RNAs
    "proteins": ("unique", "protein"),
}

topology_registry.register(NAME, TOPOLOGY)


class SrnaRegulation(Process):
    name = NAME
    topology = TOPOLOGY
    defaults = {
        "srna_ids": ["dsrA", "rprA", "arcZ", "oxyS"],
        "target_mrna_ids": ["rpoS"],
        "binding_probs": [0.3, 0.4, 0.2, 0.5],  # toy example
        "degradation_rate": 0.01,
    }

    def ports_schema(self):
        return {
            "bulk": {},
            "RNAs": {},
            "proteins": {},
        }

    def next_update(self, timestep, states):
        srna_ids = self.parameters["srna_ids"]
        target_ids = self.parameters["target_mrna_ids"]
        binding_probs = self.parameters["binding_probs"]

        update = {"RNAs": {}}

        for srna, target, p in zip(srna_ids, target_ids * len(srna_ids), binding_probs):
            srna_count = states["RNAs"].get(srna, 0)
            target_count = states["RNAs"].get(target, 0)

            # simple binding → reduces target mRNA
            bound = min(srna_count, target_count) * p
            update["RNAs"][target] = -bound
            update["RNAs"][srna] = -bound

        return update
