import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse
from vivarium.core.process import Process
from vivarium.core.composition import simulate_process
from wholecell.utils import units

# Constants
NAME = "transcript_initiation_stationary"
TOPOLOGY = {
    "bulk": ("bulk",),
    "environment": ("environment",),
    "listeners": ("listeners",),
    "timestep": ("timestep",),
    "promoters": ("promoters",),
    "boundary": ("boundary",),
    "global": ("global",),
}

np = np
plt = plt


class StationaryPhaseController:
    """
    Models stationary phase responses in E. coli:
    - ppGpp synthesis by SpoT based on nutrient/growth conditions
    - ppGpp-dependent RpoS (sigma-S) upregulation
    - Sigma factor competition between RpoD (sigma-70) and RpoS
    """

    def __init__(self, parameters):
        # ppGpp synthesis parameters (SpoT activity)
        self.spot_synthesis_rate = parameters.get("spot_synthesis_rate", 100.0)  # molecules/s
        self.spot_degradation_rate = parameters.get("spot_degradation_rate", 50.0)  # molecules/s
        self.growth_rate_threshold = parameters.get("growth_rate_threshold", 0.5)  # 1/hr

        # RpoS regulation parameters
        self.rpos_basal_synthesis = parameters.get("rpos_basal_synthesis", 1.0)
        self.rpos_max_synthesis = parameters.get("rpos_max_synthesis", 10.0)
        self.ppgpp_K_rpos = parameters.get("ppgpp_K_rpos", 100.0)  # uM
        self.ppgpp_hill_rpos = parameters.get("ppgpp_hill_rpos", 2.0)

        # RpoS stability (ClpXP degradation is reduced in stationary phase)
        self.rpos_deg_exponential = parameters.get("rpos_deg_exponential", 0.1)  # 1/min
        self.rpos_deg_stationary = parameters.get("rpos_deg_stationary", 0.01)  # 1/min

        # Sigma factor competition parameters
        self.rpod_affinity = parameters.get("rpod_affinity", 1.0)  # relative
        self.rpos_affinity = parameters.get("rpos_affinity", 0.3)  # relative (lower)

        # Crl chaperone enhances RpoS-core RNAP binding
        self.crl_boost_factor = parameters.get("crl_boost_factor", 5.0)

        # Promoter recognition
        self.sigma70_promoters = []  # indices
        self.sigmaS_promoters = []  # indices

    def calculate_spot_activity(self, nutrients, growth_rate):
        """
        SpoT synthesizes ppGpp when nutrients are low or growth slows
        """
        # Nutrient limitation signal (0 = rich, 1 = depleted)
        nutrient_stress = 1.0 - min(1.0, nutrients / 1000.0)

        # Growth rate signal (stationary when < threshold)
        growth_stress = max(0.0, 1.0 - growth_rate / self.growth_rate_threshold)

        # Combined stress signal
        stress_signal = max(nutrient_stress, growth_stress)

        # Net ppGpp synthesis rate
        synthesis = self.spot_synthesis_rate * stress_signal

        return synthesis

    def calculate_ppgpp_level(self, current_ppgpp, spot_synthesis, timestep):
        """
        Update ppGpp concentration based on SpoT synthesis and degradation
        """
        degradation = self.spot_degradation_rate * current_ppgpp
        d_ppgpp = (spot_synthesis - degradation) * timestep
        new_ppgpp = max(0.0, current_ppgpp + d_ppgpp)

        return new_ppgpp

    def calculate_rpos_synthesis(self, ppgpp_conc):
        """
        ppGpp upregulates RpoS via multiple mechanisms:
        1. Increased rpoS transcription
        2. Increased rpoS translation (via small RNAs)
        3. Reduced ClpXP degradation
        """
        # Hill function for ppGpp activation
        hill_term = (ppgpp_conc ** self.ppgpp_hill_rpos) / \
                    (self.ppgpp_K_rpos ** self.ppgpp_hill_rpos + ppgpp_conc ** self.ppgpp_hill_rpos)

        synthesis_rate = self.rpos_basal_synthesis + \
                         (self.rpos_max_synthesis - self.rpos_basal_synthesis) * hill_term

        return synthesis_rate

    def calculate_rpos_degradation(self, growth_rate):
        """
        RpoS degradation by ClpXP is reduced in stationary phase
        """
        if growth_rate > self.growth_rate_threshold:
            # Exponential phase: high degradation
            deg_rate = self.rpos_deg_exponential
        else:
            # Stationary phase: low degradation
            deg_rate = self.rpos_deg_stationary

        return deg_rate

    def calculate_sigma_competition(self, core_rnap, rpod_level, rpos_level, crl_level):
        """
        Competition for core RNAP between sigma-70 (RpoD) and sigma-S (RpoS)
        Following mass-action kinetics
        """
        # Crl enhances RpoS binding to core RNAP
        effective_rpos_affinity = self.rpos_affinity
        if crl_level > 0:
            effective_rpos_affinity *= self.crl_boost_factor

        # Calculate holoenzyme fractions
        total_binding = (self.rpod_affinity * rpod_level +
                         effective_rpos_affinity * rpos_level)

        if total_binding > 0:
            rpod_fraction = (self.rpod_affinity * rpod_level) / total_binding
            rpos_fraction = (effective_rpos_affinity * rpos_level) / total_binding
        else:
            rpod_fraction = 0.5
            rpos_fraction = 0.5

        # Holoenzyme counts
        rnap_sigma70 = core_rnap * rpod_fraction
        rnap_sigmaS = core_rnap * rpos_fraction

        return {
            "RNAP_sigma70": rnap_sigma70,
            "RNAP_sigmaS": rnap_sigmaS,
            "rpod_fraction": rpod_fraction,
            "rpos_fraction": rpos_fraction,
        }


class TranscriptInitiation(Process):
    """
    Enhanced TranscriptInitiation with stationary phase regulation via ppGpp and RpoS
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
            self.delta_prob_matrix = sparse.csr_matrix(
                (
                    self.delta_prob["deltaV"],
                    (self.delta_prob["deltaI"], self.delta_prob["deltaJ"]),
                ),
                shape=self.delta_prob["shape"],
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
        return {
            "environment": {
                "media_id": {
                    "_default": "minimal",
                    "_updater": "set",
                    "_divider": "set",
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
                    "_divider": "binomial",
                    "_emit": True,
                }
            },
            "listeners": {
                "mass": {
                    "_default": {},
                    "_updater": "set",
                    "_divider": "set",
                },
                "ppgpp_conc": {
                    "_default": 0.0,
                    "_updater": "set",
                    "_emit": True,
                },
                "rpos_level": {
                    "_default": 0.0,
                    "_updater": "set",
                    "_emit": True,
                },
                "sigma_fractions": {
                    "_default": {},
                    "_updater": "set",
                    "_emit": True,
                },
            },
            "timestep": {
                "_default": 1.0,
                "_updater": "set",
            },
            "promoters": {
                "*": {
                    "_default": [],
                    "_updater": "set",
                }
            },
            "boundary": {
                "volume": {
                    "_default": 1e-15,
                    "_updater": "set",
                }
            },
            "global": {
                "*": {
                    "_default": 0,
                    "_updater": "set",
                }
            },
        }

    def calculate_request(self, timestep, states):
        """Calculate transcription initiation requests"""

        # Get molecule indices
        bulk_ids = [mol[0] for mol in states["bulk"]]
        if self.ppgpp_idx is None:
            self.ppgpp_idx = bulk_ids.index(self.ppgpp) if self.ppgpp in bulk_ids else None
        if self.inactive_RNAP_idx is None:
            self.inactive_RNAP_idx = (
                bulk_ids.index(self.inactive_RNAP)
                if self.inactive_RNAP in bulk_ids
                else None
            )

        if self.stationary_phase_regulation:
            if self.rpos_idx is None:
                self.rpos_idx = bulk_ids.index(self.rpos_id) if self.rpos_id in bulk_ids else None
            if self.rpod_idx is None:
                self.rpod_idx = bulk_ids.index(self.rpod_id) if self.rpod_id in bulk_ids else None
            if self.spot_idx is None:
                self.spot_idx = bulk_ids.index(self.spot_id) if self.spot_id in bulk_ids else None
            if self.crl_idx is None:
                self.crl_idx = bulk_ids.index(self.crl_id) if self.crl_id in bulk_ids else None

        # Get molecule counts
        bulk_counts = {mol[0]: mol[1] for mol in states["bulk"]}
        inactive_rnap = bulk_counts.get(self.inactive_RNAP, 0)
        ppgpp_count = bulk_counts.get(self.ppgpp, 0)

        # Get volume and calculate ppGpp concentration
        volume = states["boundary"]["volume"]
        ppgpp_conc = ppgpp_count / (self.n_avogadro * volume) * 1e6 if volume > 0 else 0.0  # uM

        # Stationary phase regulation
        if self.stationary_phase_regulation:
            nutrients = states["environment"].get("nutrients", 1000.0)
            growth_rate = states["environment"].get("growth_rate", 1.0)

            # SpoT synthesizes ppGpp based on stress
            spot_synthesis = self.stationary_controller.calculate_spot_activity(
                nutrients, growth_rate
            )

            # Update ppGpp level (will be applied in evolve_state)
            new_ppgpp = self.stationary_controller.calculate_ppgpp_level(
                ppgpp_count, spot_synthesis, timestep
            )
            ppgpp_conc = new_ppgpp / (self.n_avogadro * volume) * 1e6 if volume > 0 else 0.0

            # RpoS synthesis and degradation
            rpos_count = bulk_counts.get(self.rpos_id, 0)
            rpos_synthesis = self.stationary_controller.calculate_rpos_synthesis(ppgpp_conc)
            rpos_degradation = self.stationary_controller.calculate_rpos_degradation(growth_rate)

            # Get sigma factor counts
            rpod_count = bulk_counts.get(self.rpod_id, 1000)  # default high
            crl_count = bulk_counts.get(self.crl_id, 0)

            # Calculate sigma competition for core RNAP
            sigma_comp = self.stationary_controller.calculate_sigma_competition(
                inactive_rnap, rpod_count, rpos_count, crl_count
            )
        else:
            sigma_comp = {
                "RNAP_sigma70": inactive_rnap,
                "RNAP_sigmaS": 0,
                "rpod_fraction": 1.0,
                "rpos_fraction": 0.0,
            }

        # Calculate active RNAP fraction based on ppGpp
        if self.ppgpp_regulation:
            self.fracActiveRnap = self.get_rnap_active_fraction_from_ppGpp(ppgpp_conc)
        else:
            media = states["environment"]["media_id"]
            self.fracActiveRnap = self.fracActiveRnapDict.get(media, 0.2)

        # Calculate elongation rate
        media = states["environment"]["media_id"]
        self.rnaPolymeraseElongationRate = self.rnaPolymeraseElongationRateDict.get(
            media, 50.0
        )

        # Generate elongation rates
        self.elongation_rates = self.make_elongation_rates(
            self.random_state,
            self.rnaPolymeraseElongationRate,
            timestep,
            self.variable_elongation,
        )

        # Calculate activation probabilities
        self.activationProb = self._calculateActivationProb(
            states, ppgpp_conc, sigma_comp
        )

        return {}

    def evolve_state(self, timestep, states):
        """Update transcription state"""

        # Get current counts
        bulk_ids = [mol[0] for mol in states["bulk"]]
        bulk_counts = {mol[0]: mol[1] for mol in states["bulk"]}

        # Update ppGpp if in stationary phase regulation mode
        update = {"bulk": [], "listeners": {}}

        if self.stationary_phase_regulation:
            nutrients = states["environment"].get("nutrients", 1000.0)
            growth_rate = states["environment"].get("growth_rate", 1.0)
            ppgpp_count = bulk_counts.get(self.ppgpp, 0)
            volume = states["boundary"]["volume"]

            # SpoT-mediated ppGpp synthesis
            spot_synthesis = self.stationary_controller.calculate_spot_activity(
                nutrients, growth_rate
            )
            new_ppgpp = self.stationary_controller.calculate_ppgpp_level(
                ppgpp_count, spot_synthesis, timestep
            )
            ppgpp_delta = int(new_ppgpp - ppgpp_count)

            # RpoS dynamics
            rpos_count = bulk_counts.get(self.rpos_id, 0)
            ppgpp_conc = new_ppgpp / (self.n_avogadro * volume) * 1e6 if volume > 0 else 0.0

            rpos_synthesis = self.stationary_controller.calculate_rpos_synthesis(ppgpp_conc)
            rpos_degradation = self.stationary_controller.calculate_rpos_degradation(growth_rate)

            rpos_delta = int((rpos_synthesis - rpos_degradation * rpos_count) * timestep / 60.0)

            # Update molecules
            if ppgpp_delta != 0:
                update["bulk"].append((self.ppgpp, ppgpp_delta))
            if rpos_delta != 0:
                update["bulk"].append((self.rpos_id, rpos_delta))

            # Store metrics for listeners
            update["listeners"]["ppgpp_conc"] = ppgpp_conc
            update["listeners"]["rpos_level"] = max(0, rpos_count + rpos_delta)

            # Get sigma fractions
            rpod_count = bulk_counts.get(self.rpod_id, 1000)
            crl_count = bulk_counts.get(self.crl_id, 0)
            inactive_rnap = bulk_counts.get(self.inactive_RNAP, 0)

            sigma_comp = self.stationary_controller.calculate_sigma_competition(
                inactive_rnap, rpod_count, max(0, rpos_count + rpos_delta), crl_count
            )
            update["listeners"]["sigma_fractions"] = {
                "sigma70": sigma_comp["rpod_fraction"],
                "sigmaS": sigma_comp["rpos_fraction"],
            }

        # Initiate transcripts based on activation probabilities
        # (simplified - in full model, this would create active RNAP complexes)
        initiated_transcripts = self.random_state.poisson(
            self.activationProb * self.fracActiveRnap * timestep
        )

        # Update RNA synthesis counts (placeholder)
        # In full implementation, would spawn active RNAP-DNA complexes

        return update

    def _calculateActivationProb(self, states, ppgpp_conc, sigma_comp):
        """
        Calculate transcription initiation probabilities considering:
        - Sigma factor competition
        - ppGpp effects on promoters
        - Stationary phase-specific regulation
        """

        # Base probabilities
        activation_prob = self.basal_prob.copy()

        # Apply transcription factor regulation
        # (from delta_prob_matrix, simplified here)

        # Apply sigma factor specificity
        if self.stationary_phase_regulation:
            # Sigma-70 promoters scaled by sigma-70 fraction
            if len(self.sigma70_promoter_indices) > 0:
                activation_prob[self.sigma70_promoter_indices] *= sigma_comp["rpod_fraction"]

            # Sigma-S promoters scaled by sigma-S fraction
            # AND upregulated in stationary phase
            if len(self.sigmaS_promoter_indices) > 0:
                # RpoS promoters are MORE active with more RpoS-RNAP
                sigmaS_boost = 1.0 + 10.0 * sigma_comp["rpos_fraction"]
                activation_prob[self.sigmaS_promoter_indices] *= sigmaS_boost

        # ppGpp effects: generally reduces rRNA/tRNA, maintains some mRNA
        if self.ppgpp_regulation and ppgpp_conc > 0:
            # Reduce rRNA synthesis (stringent response)
            if len(self.idx_rRNA) > 0:
                ppgpp_inhibition = 1.0 / (1.0 + ppgpp_conc / 50.0)
                activation_prob[self.idx_rRNA] *= ppgpp_inhibition

            # Reduce tRNA synthesis
            if len(self.idx_tRNA) > 0:
                ppgpp_inhibition = 1.0 / (1.0 + ppgpp_conc / 100.0)
                activation_prob[self.idx_tRNA] *= ppgpp_inhibition

        # Normalize
        activation_prob = self._rescale_initiation_probs(activation_prob, states)

        return activation_prob

    def _rescale_initiation_probs(self, probs, states):
        """Rescale probabilities to match total RNAP capacity"""

        # Get inactive RNAP count
        bulk_counts = {mol[0]: mol[1] for mol in states["bulk"]}
        inactive_rnap = bulk_counts.get(self.inactive_RNAP, 0)

        # Scale based on available RNAP
        total_prob = np.sum(probs)
        if total_prob > 0:
            max_initiations = inactive_rnap * self.fracActiveRnap
            scale_factor = min(1.0, max_initiations / total_prob)
            probs = probs * scale_factor

        return probs


def test_transcript_initiation(return_data=False):
    """Test stationary phase transcription initiation"""

    def make_elongation_rates(random, base, time_step, variable_elongation=False):
        size = 9
        lengths = time_step * np.full(size, base, dtype=np.int64)
        return lengths.astype(np.int64)

    # Test configuration with stationary phase parameters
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
        # Sigma-specific promoters (example indices)
        "sigma70_promoter_indices": [0, 1, 2, 3, 4],  # rRNA, some mRNA
        "sigmaS_promoter_indices": [5, 6, 7, 8],  # Stationary phase genes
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
        "seed": 0,
        "time_step": 2,
    }

    transcript_initiation = TranscriptInitiation(test_config)

    # Initial state simulating transition to stationary phase
    initial_state = {
        "environment": {
            "media_id": "minimal",
            "nutrients": 500.0,  # Depleting nutrients
            "growth_rate": 0.3,  # Slow growth -> stationary
        },
        "bulk": [
            ("APORNAP-CPLX[c]", 1000),
            ("GUANOSINE-5DP-3DP[c]", 10),  # Initial low ppGpp
            ("RPOS-MONOMER[c]", 50),  # Initial low RpoS
            ("RPOD-MONOMER[c]", 1000),  # High sigma-70
            ("SPOT-MONOMER[c]", 100),  # SpoT present
            ("CRL-MONOMER[c]", 20),  # Some Crl
        ],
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
        "total_time": 600,  # 10 minutes
        "emit_step": 10,
    }

    print("Running stationary phase transcript initiation simulation...")
    data = simulate_process(transcript_initiation, settings)

    if return_data:
        return data

    return transcript_initiation


def run_plot(data):
    """Plot stationary phase dynamics"""

    # Extract time series
    time = list(data.keys())
    ppgpp_conc = [data[t]["listeners"]["ppgpp_conc"] for t in time]
    rpos_level = [data[t]["listeners"]["rpos_level"] for t in time]

    # Extract sigma fractions if available
    sigma70_frac = []
    sigmaS_frac = []
    for t in time:
        sf = data[t]["listeners"].get("sigma_fractions", {})
        sigma70_frac.append(sf.get("sigma70", 1.0))
        sigmaS_frac.append(sf.get("sigmaS", 0.0))

    # Create figure
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))

    # Plot ppGpp
    axes[0].plot(time, ppgpp_conc, 'r-', linewidth=2)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("ppGpp (µM)")
    axes[0].set_title("ppGpp Accumulation in Stationary Phase")
    axes[0].grid(True)

    # Plot RpoS
    axes[1].plot(time, rpos_level, 'b-', linewidth=2)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("RpoS (molecules)")
    axes[1].set_title("RpoS Upregulation")
    axes[1].grid(True)

    # Plot sigma factor fractions
    axes[2].plot(time, sigma70_frac, 'g-', linewidth=2, label='σ70 fraction')
    axes[2].plot(time, sigmaS_frac, 'm-', linewidth=2, label='σS fraction')
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Sigma Factor Fraction")
    axes[2].set_title("Sigma Factor Competition")
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig("stationary_phase_simulation.png", dpi=300)
    print("Plot saved as 'stationary_phase_simulation.png'")
    plt.show()


def main():
    data = test_transcript_initiation(return_data=True)
    run_plot(data)
    print("\nStationary phase simulation complete!")
    print("\nKey features implemented:")
    print("1. SpoT-mediated ppGpp synthesis based on nutrient depletion")
    print("2. ppGpp-dependent RpoS upregulation")
    print("3. Sigma factor competition (σ70 vs. σS)")
    print("4. Differential ClpXP degradation of RpoS")
    print("5. Crl chaperone enhancing RpoS activity")
    print("6. Sigma-specific promoter regulation")


if __name__ == "__main__":
    main()