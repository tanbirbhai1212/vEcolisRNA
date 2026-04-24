"""
Sustained ppGpp + RpoS Stress Process
=======================================
Maintains ppGpp and optionally RpoS at target levels each timestep.
Models nutrient-limited stationary phase where RelA/SpoT balance keeps
ppGpp chronically elevated and ClpXP degradation of RpoS is reduced.
"""

from vivarium.core.process import Step
from ecoli.library.schema import numpy_schema, counts, bulk_name_to_idx
from ecoli.processes.registries import topology_registry

NAME = "ecoli-ppgpp-sustained-stress"
TOPOLOGY = {
    "bulk": ("bulk",),
    "timestep": ("timestep",),
}
topology_registry.register(NAME, TOPOLOGY)


class PpGppSustainedStress(Step):
    """Maintains ppGpp (and optionally RpoS) at target counts each timestep."""

    name = NAME
    topology = TOPOLOGY
    defaults = {
        "time_step": 1.0,
        "ppgpp_id": "GUANOSINE-5DP-3DP[c]",
        "target_count": 250000,       # ~310 µM sustained stress
        "rpos_id": "RPOS-MONOMER[c]",
        "rpos_target_count": 0,       # 0 = do not maintain RpoS
    }

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.ppgpp_id    = self.parameters["ppgpp_id"]
        self.ppgpp_target = int(self.parameters["target_count"])
        self.rpos_id     = self.parameters["rpos_id"]
        self.rpos_target  = int(self.parameters["rpos_target_count"])
        self._ppgpp_idx  = None
        self._rpos_idx   = None

    def ports_schema(self):
        return {
            "bulk": numpy_schema("bulk"),
            "timestep": {"_default": self.parameters["time_step"]},
        }

    def next_update(self, timestep, states):
        bulk_ids = states["bulk"]["id"]

        # Resolve indices once
        if self._ppgpp_idx is None:
            self._ppgpp_idx = bulk_name_to_idx(self.ppgpp_id, bulk_ids)
        if self._rpos_idx is None and self.rpos_target > 0:
            try:
                self._rpos_idx = bulk_name_to_idx(self.rpos_id, bulk_ids)
            except Exception:
                self._rpos_idx = None

        updates = []

        # Maintain ppGpp
        curr_ppgpp = int(counts(states["bulk"], self._ppgpp_idx))
        delta_ppgpp = self.ppgpp_target - curr_ppgpp
        if delta_ppgpp != 0:
            updates.append((self._ppgpp_idx, delta_ppgpp))

        # Maintain RpoS (only if target > 0 and molecule exists)
        if self.rpos_target > 0 and self._rpos_idx is not None:
            curr_rpos = int(counts(states["bulk"], self._rpos_idx))
            # Only replenish if below target (don't cap natural accumulation)
            if curr_rpos < self.rpos_target:
                updates.append((self._rpos_idx, self.rpos_target - curr_rpos))

        if not updates:
            return {}
        return {"bulk": updates}
