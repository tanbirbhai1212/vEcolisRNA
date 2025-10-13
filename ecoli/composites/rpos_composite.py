"""
RpoSRegulationComposite
Bundles RpoS lifecycle, sigma competition, and promoter routing.
"""

from vivarium.core.composer import Composite
from ecoli.processes.sigma_factor_competition.rpos_lifecycle import RpoS_Lifecycle
from ecoli.processes.sigma_factor_competition.rnap_sigma_allocator import (
    RNAP_Sigma_Allocator,
)
from ecoli.processes.sigma_factor_competition.promoter_router import Promoter_Router


class RpoSRegulationComposite(Composite):
    name = "RpoS_Composite"

    def generate_processes(self, config=None):
        return {
            "RpoS_Lifecycle": RpoS_Lifecycle(config=config),
            "RNAP_Sigma_Allocator": RNAP_Sigma_Allocator(config=config),
            "Promoter_Router": Promoter_Router(config=config),
        }

    def generate_topology(self, config=None):
        return {
            "RpoS_Lifecycle": {"bulk": "bulk", "environment": "environment"},
            "RNAP_Sigma_Allocator": {
                "bulk": "bulk",
                "rnap": "rnap",
                "transcription": "transcription",
            },
            "Promoter_Router": {"transcription": "transcription"},
        }
