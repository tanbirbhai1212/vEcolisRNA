"""
Stationary Phase Transcript Initiation Process

This module implements stationary phase-specific transcription initiation
with enhanced regulation via ppGpp and RpoS sigma factor competition.
"""
import numpy as np
import matplotlib.pyplot as plt
from vivarium.core.composition import simulate_process

import pickle
from ecoli.library.sim_data import LoadSimData

import numpy as np
from scipy import sparse

from vivarium.core.process import Step
from vivarium.core.composition import  simulate_process
from ecoli.processes.registries import topology_registry
from ecoli.processes.partition import PartitionedProcess
import numpy as np
import scipy.sparse
import matplotlib.pyplot as plt
from typing import cast

from vivarium.core.composition import simulate_process

from ecoli.library.schema import (
    create_unique_indices,
    listener_schema,
    numpy_schema,
    counts,
    attrs,
    bulk_name_to_idx,
    MetadataArray,
)

from wholecell.utils import units
from wholecell.utils.random import stochasticRound
from wholecell.utils.unit_struct_array import UnitStructArray

from ecoli.library.data_predicates import monotonically_decreasing, all_nonnegative
from scipy.stats import chisquare

"""
Stationary Phase Transcript Initiation Process

Enhanced transcription initiation with RpoS (sigma-S) regulation
for modeling stationary phase entry in E. coli.
"""

import numpy as np
from scipy import sparse
from vivarium.core.process import Step
from vivarium.core.composition import simulate_process

# Constants
NAME = "stationary_phase_transcript_initiation"
TOPOLOGY = {
    "environment": ("environment",),
    "bulk": ("bulk",),
    "listeners": ("listeners",),
    "timestep": ("timestep",),
    "promoters": ("promoters",),
    "boundary": ("boundary",),
    "global": ("global",),
}


class StationaryPhaseController:
    """
    Controller for stationary phase regulation via ppGpp and RpoS
    """

    def __init__(self, parameters):
        """Initialize stationary phase controller with regulation parameters"""
        self.spot_synthesis_rate = parameters["spot_synthesis_rate"]
        self.spot_degradation_rate = parameters["spot_degradation_rate"]
        self.growth_rate_threshold = parameters["growth_rate_threshold"]
        self.rpos_basal_synthesis = parameters["rpos_basal_synthesis"]
        self.rpos_max_synthesis = parameters["rpos_max_synthesis"]
        self.ppgpp_K_rpos = parameters["ppgpp_K_rpos"]
        self.ppgpp_hill_rpos = parameters["ppgpp_hill_rpos"]
        self.rpos_deg_exponential = parameters["rpos_deg_exponential"]
        self.rpos_deg_stationary = parameters["rpos_deg_stationary"]
        self.rpod_affinity = parameters["rpod_affinity"]
        self.rpos_affinity = parameters["rpos_affinity"]
        self.crl_boost_factor = parameters["crl_boost_factor"]

    def calculate_spot_activity(self, growth_rate):
        """
        Calculate SpoT synthetase/hydrolase activity based on growth rate

        Args:
            growth_rate: Current growth rate

        Returns:
            Net ppGpp synthesis rate
        """
        if growth_rate < self.growth_rate_threshold:
            # Slow growth - synthetase activity dominates
            activity = self.spot_synthesis_rate
        else:
            # Fast growth - hydrolase activity dominates
            activity = -self.spot_degradation_rate
        return activity

    def calculate_ppgpp_level(self, current_ppgpp, spot_activity, timestep):
        """
        Update ppGpp level based on SpoT activity

        Args:
            current_ppgpp: Current ppGpp count
            spot_activity: Net synthesis rate from SpoT
            timestep: Time step duration

        Returns:
            Updated ppGpp count
        """
        delta_ppgpp = spot_activity * timestep
        new_ppgpp = max(0, current_ppgpp + delta_ppgpp)
        return new_ppgpp

    def calculate_rpos_synthesis(self, ppgpp_conc):
        """
        Calculate RpoS synthesis rate based on ppGpp concentration

        Args:
            ppgpp_conc: ppGpp concentration

        Returns:
            RpoS synthesis rate
        """
        # Hill function for ppGpp activation of RpoS synthesis
        activation = (ppgpp_conc ** self.ppgpp_hill_rpos) / (
                self.ppgpp_K_rpos ** self.ppgpp_hill_rpos
                + ppgpp_conc ** self.ppgpp_hill_rpos
        )
        synthesis_rate = (
                self.rpos_basal_synthesis
                + (self.rpos_max_synthesis - self.rpos_basal_synthesis) * activation
        )
        return synthesis_rate

    def calculate_rpos_degradation(self, growth_rate, crl_level):
        """
        Calculate RpoS degradation rate

        Args:
            growth_rate: Current growth rate
            crl_level: ClpXP adaptor protein level

        Returns:
            RpoS degradation rate
        """
        if growth_rate < self.growth_rate_threshold:
            base_deg = self.rpos_deg_stationary
        else:
            base_deg = self.rpos_deg_exponential

        # Crl stabilizes RpoS by competing with degradation
        crl_effect = self.crl_boost_factor * crl_level
        degradation_rate = base_deg / (1 + crl_effect)
        return degradation_rate

    def calculate_sigma_competition(self, rpod_level, rpos_level):
        """
        Calculate sigma factor competition for core RNAP

        Args:
            rpod_level: RpoD (sigma-70) level
            rpos_level: RpoS (sigma-S) level

        Returns:
            Tuple of (sigma70_fraction, sigmaS_fraction)
        """
        # Weighted competition based on relative affinities
        weighted_rpod = rpod_level * self.rpod_affinity
        weighted_rpos = rpos_level * self.rpos_affinity
        total_weighted = weighted_rpod + weighted_rpos

        if total_weighted > 0:
            sigma70_fraction = weighted_rpod / total_weighted
            sigmaS_fraction = weighted_rpos / total_weighted
        else:
            sigma70_fraction = 1.0
            sigmaS_fraction = 0.0

        return sigma70_fraction, sigmaS_fraction


class TranscriptInitiationRpoS(Step):
    """
    Stationary Phase Transcript Initiation Process

    Implements transcription initiation with enhanced regulation via:
    - ppGpp-mediated stringent response
    - RpoS (sigma-S) competition with RpoD (sigma-70)
    - Nutrient and growth rate sensing
    - Sigma factor-specific promoter preferences
    """

    name = NAME
    topology = TOPOLOGY
    defaults = {
        "fracActiveRnapDict": {},
        "rnaLengths": np.array([]),
        "rnaPolymeraseElongationRateDict": {},
        "variable_elongation": False,
        "make_elongation_rates": (
            lambda random, rate, timestep, variable: np.array([])
        ),
        "active_rnap_footprint_size": 24,
        "basal_prob": np.array([]),
        "delta_prob": {"deltaI": [], "deltaJ": [], "deltaV": [], "shape": tuple()},
        "get_delta_prob_matrix": None,
        "perturbations": {},
        "rna_data": {},
        "get_rnap_active_fraction_from_ppGpp": lambda x: 0.1,
        "idx_rRNA": np.array([]),
        "idx_mRNA": np.array([]),
        "idx_tRNA": np.array([]),
        "idx_rprotein": np.array([]),
        "idx_rnap": np.array([]),
        "rnaSynthProbFractions": {},
        "rnaSynthProbRProtein": {},
        "rnaSynthProbRnaPolymerase": {},
        "replication_coordinate": np.array([]),
        "transcription_direction": np.array([]),
        "n_avogadro": 6.02214076e23,
        "cell_density": 1100,
        "ppgpp": "GUANOSINE-5DP-3DP[c]",
        "inactive_RNAP": "APORNAP-CPLX[c]",
        "rpos_id": "RPOS-MONOMER[c]",
        "rpod_id": "RPOD-MONOMER[c]",
        "spot_id": "SPOT-MONOMER[c]",
        "crl_id": "CRL-MONOMER[c]",
        "synth_prob": lambda concentration, copy: 0.0,
        "copy_number": lambda x: x,
        "ppgpp_regulation": True,
        "stationary_phase_regulation": True,
        # Stationary phase parameters
        "spot_synthesis_rate": 100.0,
        "spot_degradation_rate": 50.0,
        "growth_rate_threshold": 0.5,
        "rpos_basal_synthesis": 1.0,
        "rpos_max_synthesis": 10.0,
        "ppgpp_K_rpos": 100.0,
        "ppgpp_hill_rpos": 2.0,
        "rpos_deg_exponential": 0.1,
        "rpos_deg_stationary": 0.01,
        "rpod_affinity": 1.0,
        "rpos_affinity": 0.3,
        "crl_boost_factor": 5.0,
        # Sigma-specific promoters
        "sigma70_promoter_indices": [],
        "sigmaS_promoter_indices": [],
        # attenuation
        "trna_attenuation": False,
        "attenuated_rna_indices": np.array([]),
        "attenuation_adjustments": np.array([]),
        # random seed
        "seed": 0,
        "emit_unique": False,
    }

    def __init__(self, parameters=None):
        super().__init__(parameters)

# Load sim_data if path is provided

        if parameters and "sim_data_path" in parameters:
            sim_data_path = parameters["sim_data_path"]
            # Method 1: Load via LoadSimData wrapper (recommended)
            load_sim_data = LoadSimData(sim_data_path)
            self.sim_data = load_sim_data.sim_data

        # Load basic transcription parameters
        self.fracActiveRnapDict = self.parameters["fracActiveRnapDict"]
        self.rnaLengths = self.parameters["rnaLengths"]
        self.rnaPolymeraseElongationRateDict = self.parameters[
            "rnaPolymeraseElongationRateDict"
        ]
        self.variable_elongation = self.parameters["variable_elongation"]
        self.make_elongation_rates = self.parameters["make_elongation_rates"]
        self.active_rnap_footprint_size = self.parameters["active_rnap_footprint_size"]

        # Initialize synthesis probability matrices
        self.basal_prob = self.parameters["basal_prob"].copy()
        self.trna_attenuation = self.parameters["trna_attenuation"]
        if self.trna_attenuation:
            self.attenuated_rna_indices = self.parameters["attenuated_rna_indices"]
            self.attenuation_adjustments = self.parameters["attenuation_adjustments"]
            self.basal_prob[self.attenuated_rna_indices] += self.attenuation_adjustments

        self.n_TUs = len(self.basal_prob)
        self.delta_prob = self.parameters["delta_prob"]

        if self.parameters["get_delta_prob_matrix"] is not None:
            self.delta_prob_matrix = self.parameters["get_delta_prob_matrix"](
                dense=True, ppgpp=self.parameters["ppgpp_regulation"]
            )
        else:
            # Fixed: Extract shape first and use coo_matrix for proper construction
            shape = self.delta_prob["shape"]
            self.delta_prob_matrix = sparse.coo_matrix(
                (
                    self.delta_prob["deltaV"],
                    (self.delta_prob["deltaI"], self.delta_prob["deltaJ"]),
                ),
                shape=shape,
            ).toarray()

        # Genetic perturbations
        self.genetic_perturbations = {}
        self.perturbations = self.parameters["perturbations"]
        self.rna_data = self.parameters["rna_data"]

        if len(self.perturbations) > 0:
            probability_indexes = [
                (index, self.perturbations[rna_data["id"]])
                for index, rna_data in enumerate(self.rna_data)
                if rna_data["id"] in self.perturbations
            ]

            self.genetic_perturbations = {
                "fixedRnaIdxs": [pair[0] for pair in probability_indexes],
                "fixedSynthProbs": [pair[1] for pair in probability_indexes],
            }

        # RNA ID groups
        self.idx_rRNA = self.parameters["idx_rRNA"]
        self.idx_mRNA = self.parameters["idx_mRNA"]
        self.idx_tRNA = self.parameters["idx_tRNA"]
        self.idx_rprotein = self.parameters["idx_rprotein"]
        self.idx_rnap = self.parameters["idx_rnap"]

        # Synthesis probabilities
        self.rnaSynthProbFractions = self.parameters["rnaSynthProbFractions"]
        self.rnaSynthProbRProtein = self.parameters["rnaSynthProbRProtein"]
        self.rnaSynthProbRnaPolymerase = self.parameters["rnaSynthProbRnaPolymerase"]

        # Coordinates and directions
        self.replication_coordinate = self.parameters["replication_coordinate"]
        self.transcription_direction = self.parameters["transcription_direction"]

        # Molecule IDs
        self.inactive_RNAP = self.parameters["inactive_RNAP"]
        self.ppgpp = self.parameters["ppgpp"]
        self.rpos_id = self.parameters["rpos_id"]
        self.rpod_id = self.parameters["rpod_id"]
        self.spot_id = self.parameters["spot_id"]
        self.crl_id = self.parameters["crl_id"]

        # ppGpp control
        self.n_avogadro = self.parameters["n_avogadro"]
        self.cell_density = self.parameters["cell_density"]
        self.synth_prob = self.parameters["synth_prob"]
        self.copy_number = self.parameters["copy_number"]
        self.ppgpp_regulation = self.parameters["ppgpp_regulation"]
        self.get_rnap_active_fraction_from_ppGpp = self.parameters[
            "get_rnap_active_fraction_from_ppGpp"
        ]

        # Stationary phase regulation
        self.stationary_phase_regulation = self.parameters["stationary_phase_regulation"]
        if self.stationary_phase_regulation:
            self.stationary_controller = StationaryPhaseController(self.parameters)
            self.sigma70_promoter_indices = np.array(
                self.parameters.get("sigma70_promoter_indices", [])
            )
            self.sigmaS_promoter_indices = np.array(
                self.parameters.get("sigmaS_promoter_indices", [])
            )

        # Random state
        self.seed = self.parameters["seed"]
        self.random_state = np.random.RandomState(seed=self.seed)

        # Helper indices
        self.ppgpp_idx = None
        self.rpos_idx = None
        self.rpod_idx = None
        self.spot_idx = None
        self.crl_idx = None

        # State tracking
        self.fracActiveRnap = 0.0
        self.inactive_RNAP_idx = None
        self.promoter_init_probs = None
        self.rnaPolymeraseElongationRate = 0.0
        self.elongation_rates = None
        self.activationProb = None

    def ports_schema(self):
        """Define the schema for input/output ports"""
        return {
            "environment": {
                "media_id": {
                    "_default": "minimal",
                    "_updater": "set",
                },
                "nutrients": {
                    "_default": 1000.0,
                    "_updater": "set",
                },
                "growth_rate": {
                    "_default": 1.0,
                    "_updater": "set",
                },
            },
            "bulk": {
                "*": {
                    "_default": 0,
                    "_updater": "set",
                }
            },
            "listeners": {
                "mass": {
                    "_default": {},
                    "_updater": "set",
                },
                "ppgpp_conc": {
                    "_default": 0.0,
                    "_updater": "set",
                },
                "rpos_level": {
                    "_default": 0.0,
                    "_updater": "set",
                },
                "sigma_fractions": {
                    "_default": {},
                    "_updater": "set",
                },
            },
            "timestep": {
                "_default": 1.0,
            },
            "promoters": {
                "*": {
                    "_default": 0.0,
                    "_updater": "set",
                }
            },
            "boundary": {
                "volume": {
                    "_default": 1e-15,
                    "_updater": "set",
                },
            },
            "global": {
                "_default": {},
                "_updater": "set",
            },
        }

    def next_update(self, timestep, states):
        """
        Calculate next update for transcription initiation

        Args:
            timestep: Time step duration
            states: Current simulation state

        Returns:
            Update dictionary
        """
        # Get current state
        environment = states["environment"]
        bulk = states["bulk"]
        listeners = states["listeners"]
        volume = states["boundary"]["volume"]

        # Get growth rate and nutrient status
        growth_rate = environment.get("growth_rate", 1.0)
        nutrients = environment.get("nutrients", 1000.0)

        # Initialize update dictionary
        update = {
            "bulk": {},
            "listeners": {},
            "promoters": {},
        }

        # Handle stationary phase regulation
        if self.stationary_phase_regulation:
            # Get current molecule counts
            ppgpp_count = bulk.get(self.ppgpp, 0)
            rpos_count = bulk.get(self.rpos_id, 0)
            rpod_count = bulk.get(self.rpod_id, 0)
            spot_count = bulk.get(self.spot_id, 0)
            crl_count = bulk.get(self.crl_id, 0)

            # Calculate ppGpp dynamics
            spot_activity = self.stationary_controller.calculate_spot_activity(
                growth_rate
            )
            new_ppgpp = self.stationary_controller.calculate_ppgpp_level(
                ppgpp_count, spot_activity, timestep
            )

            # Calculate ppGpp concentration
            ppgpp_conc = new_ppgpp / (self.n_avogadro * volume) if volume > 0 else 0

            # Calculate RpoS synthesis and degradation
            rpos_synthesis = self.stationary_controller.calculate_rpos_synthesis(
                ppgpp_conc
            )
            rpos_degradation = self.stationary_controller.calculate_rpos_degradation(
                growth_rate, crl_count
            )

            # Update RpoS level
            delta_rpos = (rpos_synthesis - rpos_degradation * rpos_count) * timestep
            new_rpos = max(0, rpos_count + delta_rpos)

            # Calculate sigma factor competition
            sigma70_frac, sigmaS_frac = (
                self.stationary_controller.calculate_sigma_competition(
                    rpod_count, new_rpos
                )
            )

            # Update bulk molecules
            update["bulk"][self.ppgpp] = int(new_ppgpp) - ppgpp_count
            update["bulk"][self.rpos_id] = int(new_rpos) - rpos_count

            # Update listeners
            update["listeners"]["ppgpp_conc"] = ppgpp_conc
            update["listeners"]["rpos_level"] = float(new_rpos)
            update["listeners"]["sigma_fractions"] = {
                "sigma70": sigma70_frac,
                "sigmaS": sigmaS_frac,
            }

            # Adjust promoter probabilities based on sigma factors
            if len(self.sigma70_promoter_indices) > 0:
                for idx in self.sigma70_promoter_indices:
                    promoter_id = f"promoter_{idx}"
                    base_prob = self.basal_prob[idx]
                    update["promoters"][promoter_id] = base_prob * sigma70_frac

            if len(self.sigmaS_promoter_indices) > 0:
                for idx in self.sigmaS_promoter_indices:
                    promoter_id = f"promoter_{idx}"
                    base_prob = self.basal_prob[idx]
                    update["promoters"][promoter_id] = base_prob * sigmaS_frac

        return update


def test_stationary_phase_transcript_initiation():
    """Test stationary phase transcription initiation"""

    def make_elongation_rates(random, base, time_step, variable_elongation=False):
        size = 9
        lengths = time_step * np.full(size, base, dtype=np.int64)
        return lengths.astype(np.int64)

    # Test configuration
    test_config = {
        "fracActiveRnapDict": {"minimal": 0.2},
        "rnaLengths": np.array([45, 450, 600, 700, 800, 900, 1200, 4000, 7000]),
        "rnaPolymeraseElongationRateDict": {"minimal": 50.0},
        "make_elongation_rates": make_elongation_rates,
        "basal_prob": np.array([1e-7, 1e-7, 1e-7, 1e-7, 1e-6, 1e-6, 1e-6, 1e-5, 1e-5]),
        "delta_prob": {
            "deltaV": [-1e-3, -1e-5, -1e-6, 1e-7, 1e-6, 1e-6, 1e-5],
            "deltaI": [0, 1, 2, 3, 4, 5, 6],
            "deltaJ": [0, 1, 2, 3, 0, 1, 2],
            "shape": (9, 4),
        },
        "rna_data": [],
        "idx_rRNA": np.array([0, 1, 2]),
        "idx_mRNA": np.array([3, 4, 5]),
        "idx_tRNA": np.array([6, 7, 8]),
        "idx_rprotein": np.array([3]),
        "idx_rnap": np.array([4]),
        "rnaSynthProbFractions": {"minimal": {"mRna": 0.25, "tRna": 0.6, "rRna": 0.15}},
        "rnaSynthProbRProtein": {"minimal": np.array([0.06])},
        "rnaSynthProbRnaPolymerase": {"minimal": np.array([0.04])},
        "replication_coordinate": np.array([0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]),
        "transcription_direction": np.array([True, True, True, False, False, True, False, False, True]),
        "inactive_RNAP": "APORNAP-CPLX[c]",
        "ppgpp": "GUANOSINE-5DP-3DP[c]",
        "rpos_id": "RPOS-MONOMER[c]",
        "rpod_id": "RPOD-MONOMER[c]",
        "spot_id": "SPOT-MONOMER[c]",
        "crl_id": "CRL-MONOMER[c]",
        "ppgpp_regulation": True,
        "stationary_phase_regulation": True,
        "sigma70_promoter_indices": [0, 1, 2, 3, 4],
        "sigmaS_promoter_indices": [5, 6, 7, 8],
        "spot_synthesis_rate": 100.0,
        "spot_degradation_rate": 50.0,
        "growth_rate_threshold": 0.5,
        "rpos_basal_synthesis": 1.0,
        "rpos_max_synthesis": 10.0,
        "ppgpp_K_rpos": 100.0,
        "ppgpp_hill_rpos": 2.0,
        "rpos_deg_exponential": 0.1,
        "rpos_deg_stationary": 0.01,
        "rpod_affinity": 1.0,
        "rpos_affinity": 0.3,
        "crl_boost_factor": 5.0,
        "seed": 0,
        "time_step": 2,
    }

    transcript_initiation = TranscriptInitiationRpoS(test_config)

    # Initial state
    initial_state = {
        "environment": {
            "media_id": "minimal",
            "nutrients": 500.0,
            "growth_rate": 0.3,
        },
        "bulk": {
            "APORNAP-CPLX[c]": 1000,
            "GUANOSINE-5DP-3DP[c]": 10,
            "RPOS-MONOMER[c]": 50,
            "RPOD-MONOMER[c]": 1000,
            "SPOT-MONOMER[c]": 100,
            "CRL-MONOMER[c]": 20,
        },
        "listeners": {
            "mass": {"cell_mass": 1000, "dry_mass": 500},
            "ppgpp_conc": 0.0,
            "rpos_level": 50.0,
            "sigma_fractions": {},
        },
        "timestep": 2.0,
        "promoters": {},
        "boundary": {"volume": 1e-15},
        "global": {},
    }

    # Run simulation
    settings = {
        "initial_state": initial_state,
        "total_time": 600,
        "emit_step": 10,
    }

    print("Running stationary phase transcript initiation simulation...")
    data = simulate_process(transcript_initiation, settings)

    print("Simulation completed successfully!")
    return transcript_initiation


if __name__ == "__main__":
    test_stationary_phase_transcript_initiation()