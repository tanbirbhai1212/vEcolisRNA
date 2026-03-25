"""
==================================
Transcript Initiation with Sigma Factors
==================================

This process is a sigma-factor-aware extension of the original
TranscriptInitiation PartitionedProcess.

Design principle:
- keep the original process structure and behavior as much as possible
- add a sigma competition layer that modulates promoter initiation
  probabilities before multinomial sampling

Main additions:
1. sigma factor abundances are read from bulk
2. each TU has promoter preferences over sigma factors
3. effective sigma activity is computed from abundance, binding affinity,
   optional Crl activation, and optional ppGpp bias
4. promoter initiation probabilities are scaled by sigma availability

Notes:
- This still follows the original vEcoli philosophy: determine total RNAP
  activation first, then distribute initiations across promoters.
- We do NOT change topology, listener structure, or the bulk of the update logic.
- If sigma-specific information is not provided, behavior defaults to something
  very close to the original implementation.
"""

import os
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

from ecoli.processes.registries import topology_registry
from ecoli.processes.partition import PartitionedProcess


NAME = "ecoli-transcript-initiation-sigma"
TOPOLOGY = {
    "environment": ("environment",),
    "full_chromosomes": ("unique", "full_chromosome"),
    "RNAs": ("unique", "RNA"),
    "active_RNAPs": ("unique", "active_RNAP"),
    "promoters": ("unique", "promoter"),
    "bulk": ("bulk",),
    "listeners": ("listeners",),
    "timestep": ("timestep",),
}
topology_registry.register(NAME, TOPOLOGY)


class TranscriptInitiationSigma(PartitionedProcess):
    """Sigma-aware Transcript Initiation PartitionedProcess."""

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
        "active_rnap_foorprint_size": 1,
        "basal_prob": np.array([]),
        "delta_prob": {"deltaI": [], "deltaJ": [], "deltaV": [], "shape": tuple()},
        "get_delta_prob_matrix": None,
        "perturbations": {},
        "rna_data": {},
        "active_rnap_footprint_size": 24 * units.nt,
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
        "n_avogadro": 6.02214076e23 / units.mol,
        "cell_density": 1100 * units.g / units.L,
        "ppgpp": "ppGpp",
        "inactive_RNAP": "APORNAP-CPLX[c]",
        "synth_prob": lambda concentration, copy: 0.0,
        "copy_number": lambda x: x,
        "ppgpp_regulation": False,
        # attenuation
        "trna_attenuation": False,
        "attenuated_rna_indices": np.array([]),
        "attenuation_adjustments": np.array([]),
        # sigma-factor layer
        "sigma_factor_ids": [],
        "sigma_factor_names": [],
        "sigma_binding_affinities": np.array([]),
        "promoter_sigma_weights": np.array([]),  # shape (n_TUs, n_sigma)
        "sigma_activity_scaling": np.array([]),
        "sigma_ppgpp_sensitivity": np.array([]),
        "use_crl": False,
        "crl": "CRL[c]",
        "crl_target_sigma": "RpoS",
        "crl_boost": 0.0,
        # random seed
        "seed": 0,
        "emit_unique": False,
    }

    def __init__(self, parameters=None):
        super().__init__(parameters)

        # Original parameters
        self.fracActiveRnapDict = self.parameters["fracActiveRnapDict"]
        self.rnaLengths = self.parameters["rnaLengths"]
        self.rnaPolymeraseElongationRateDict = self.parameters[
            "rnaPolymeraseElongationRateDict"
        ]
        self.variable_elongation = self.parameters["variable_elongation"]
        self.make_elongation_rates = self.parameters["make_elongation_rates"]
        self.active_rnap_footprint_size = self.parameters["active_rnap_footprint_size"]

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
            self.delta_prob_matrix = scipy.sparse.csr_matrix(
                (
                    self.delta_prob["deltaV"],
                    (self.delta_prob["deltaI"], self.delta_prob["deltaJ"]),
                ),
                shape=self.delta_prob["shape"],
            ).toarray()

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

        self.idx_rRNA = self.parameters["idx_rRNA"]
        self.idx_mRNA = self.parameters["idx_mRNA"]
        self.idx_tRNA = self.parameters["idx_tRNA"]
        self.idx_rprotein = self.parameters["idx_rprotein"]
        self.idx_rnap = self.parameters["idx_rnap"]

        self.rnaSynthProbFractions = self.parameters["rnaSynthProbFractions"]
        self.rnaSynthProbRProtein = self.parameters["rnaSynthProbRProtein"]
        self.rnaSynthProbRnaPolymerase = self.parameters["rnaSynthProbRnaPolymerase"]

        self.replication_coordinate = self.parameters["replication_coordinate"]
        self.transcription_direction = self.parameters["transcription_direction"]

        self.inactive_RNAP = self.parameters["inactive_RNAP"]

        self.n_avogadro = self.parameters["n_avogadro"]
        self.cell_density = self.parameters["cell_density"]
        self.ppgpp = self.parameters["ppgpp"]
        self.synth_prob = self.parameters["synth_prob"]
        self.copy_number = self.parameters["copy_number"]
        self.ppgpp_regulation = self.parameters["ppgpp_regulation"]
        self.get_rnap_active_fraction_from_ppGpp = self.parameters[
            "get_rnap_active_fraction_from_ppGpp"
        ]

        # New sigma-factor parameters
        self.sigma_factor_ids = list(self.parameters["sigma_factor_ids"])
        self.sigma_factor_names = list(self.parameters["sigma_factor_names"])
        self.sigma_binding_affinities = np.asarray(
            self.parameters["sigma_binding_affinities"], dtype=np.float64
        )
        self.promoter_sigma_weights = np.asarray(
            self.parameters["promoter_sigma_weights"], dtype=np.float64
        )
        self.sigma_activity_scaling = np.asarray(
            self.parameters["sigma_activity_scaling"], dtype=np.float64
        )
        self.sigma_ppgpp_sensitivity = np.asarray(
            self.parameters["sigma_ppgpp_sensitivity"], dtype=np.float64
        )

        self.use_crl = self.parameters["use_crl"]
        self.crl = self.parameters["crl"]
        self.crl_target_sigma = self.parameters["crl_target_sigma"]
        self.crl_boost = float(self.parameters["crl_boost"])

        self.seed = self.parameters["seed"]
        self.random_state = np.random.RandomState(seed=self.seed)

        # helper indices
        self.ppgpp_idx = None
        self.inactive_RNAP_idx = None
        self.sigma_factor_idxs = None
        self.crl_idx = None

        # for diagnostics / plotting
        self.last_sigma_activity = None

        # Fill sigma defaults if user does not supply them
        self._initialize_sigma_defaults()

    def _initialize_sigma_defaults(self):
        """Fill missing sigma-related parameters with safe defaults."""
        if len(self.sigma_factor_names) == 0 and len(self.sigma_factor_ids) == 0:
            self.sigma_factor_names = ["RpoD"]
            self.sigma_factor_ids = ["RPO-DUMMY-SIGMA"]
        elif len(self.sigma_factor_names) == 0:
            self.sigma_factor_names = list(self.sigma_factor_ids)
        elif len(self.sigma_factor_ids) == 0:
            self.sigma_factor_ids = list(self.sigma_factor_names)

        n_sigma = len(self.sigma_factor_names)

        if self.sigma_binding_affinities.size == 0:
            self.sigma_binding_affinities = np.ones(n_sigma, dtype=np.float64)

        if self.sigma_activity_scaling.size == 0:
            self.sigma_activity_scaling = np.ones(n_sigma, dtype=np.float64)

        if self.sigma_ppgpp_sensitivity.size == 0:
            self.sigma_ppgpp_sensitivity = np.zeros(n_sigma, dtype=np.float64)

        if self.promoter_sigma_weights.size == 0:
            self.promoter_sigma_weights = np.ones((self.n_TUs, n_sigma), dtype=np.float64)
        else:
            self.promoter_sigma_weights = np.asarray(
                self.promoter_sigma_weights, dtype=np.float64
            )
            assert self.promoter_sigma_weights.shape == (
                self.n_TUs,
                n_sigma,
            ), (
                "promoter_sigma_weights must have shape "
                f"({self.n_TUs}, {n_sigma}), got {self.promoter_sigma_weights.shape}"
            )

        row_sums = self.promoter_sigma_weights.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        self.promoter_sigma_weights = self.promoter_sigma_weights / row_sums

        assert len(self.sigma_factor_ids) == n_sigma
        assert self.sigma_binding_affinities.size == n_sigma
        assert self.sigma_activity_scaling.size == n_sigma
        assert self.sigma_ppgpp_sensitivity.size == n_sigma

    def ports_schema(self):
        return {
            "environment": {"media_id": {"_default": "", "_updater": "set"}},
            "bulk": numpy_schema("bulk"),
            "full_chromosomes": numpy_schema(
                "full_chromosomes", emit=self.parameters["emit_unique"]
            ),
            "promoters": numpy_schema("promoters", emit=self.parameters["emit_unique"]),
            "RNAs": numpy_schema("RNAs", emit=self.parameters["emit_unique"]),
            "active_RNAPs": numpy_schema(
                "active_RNAPs", emit=self.parameters["emit_unique"]
            ),
            "listeners": {
                "mass": {"cell_mass": {"_default": 0.0}, "dry_mass": {"_default": 0.0}},
                "rna_synth_prob": listener_schema(
                    {
                        "target_rna_synth_prob": [0.0],
                        "actual_rna_synth_prob": [0.0],
                        "tu_is_overcrowded": (
                            [False] * self.n_TUs,
                            self.rna_data["id"],
                        ),
                        "total_rna_init": 0,
                        "max_p": 0.0,
                    }
                ),
                "ribosome_data": listener_schema(
                    {
                        "rRNA_initiated_TU": [0] * len(self.idx_rRNA),
                        "rRNA_init_prob_TU": [0.0] * len(self.idx_rRNA),
                        "total_rna_init": 0,
                    }
                ),
                "rnap_data": listener_schema(
                    {"did_initialize": 0, "rna_init_event": (0, self.rna_data["id"])}
                ),
            },
            "timestep": {"_default": self.parameters["time_step"]},
        }

    def _initialize_bulk_indices(self, states):
        bulk_ids = states["bulk"]["id"]
        self.ppgpp_idx = bulk_name_to_idx(self.ppgpp, bulk_ids)
        self.inactive_RNAP_idx = bulk_name_to_idx(self.inactive_RNAP, bulk_ids)

        self.sigma_factor_idxs = []
        for sigma_id in self.sigma_factor_ids:
            try:
                idx = bulk_name_to_idx(sigma_id, bulk_ids)
            except Exception:
                idx = None
            self.sigma_factor_idxs.append(idx)

        if self.use_crl:
            try:
                self.crl_idx = bulk_name_to_idx(self.crl, bulk_ids)
            except Exception:
                self.crl_idx = None

    def _get_sigma_activity(self, states, current_media_id, ppgpp_conc=None):
        """
        Compute effective sigma activity vector from:
        - sigma abundance from bulk
        - intrinsic sigma-core affinity
        - optional sigma-specific scaling
        - optional ppGpp sensitivity
        - optional Crl boost of target sigma
        """
        n_sigma = len(self.sigma_factor_names)
        sigma_counts = np.ones(n_sigma, dtype=np.float64)

        for i, idx in enumerate(self.sigma_factor_idxs):
            if idx is not None:
                sigma_counts[i] = max(0.0, float(counts(states["bulk"], idx)))
            else:
                sigma_counts[i] = 1.0

        sigma_effective = (
            sigma_counts
            * self.sigma_binding_affinities
            * self.sigma_activity_scaling
        )

        if ppgpp_conc is not None:
            ppgpp_scalar = float(ppgpp_conc.asNumber(units.mol / units.L))
            sigma_effective *= np.exp(self.sigma_ppgpp_sensitivity * ppgpp_scalar)

        if self.use_crl and self.crl_idx is not None and self.crl_target_sigma in self.sigma_factor_names:
            crl_count = float(counts(states["bulk"], self.crl_idx))
            target_idx = self.sigma_factor_names.index(self.crl_target_sigma)
            sigma_effective[target_idx] *= (1.0 + self.crl_boost * crl_count)

        sigma_sum = sigma_effective.sum()
        if sigma_sum <= 0:
            sigma_effective = np.ones(n_sigma, dtype=np.float64) / n_sigma
        else:
            sigma_effective /= sigma_sum

        self.last_sigma_activity = sigma_effective.copy()
        return sigma_effective

    def calculate_request(self, timestep, states):
        if self.ppgpp_idx is None:
            self._initialize_bulk_indices(states)

        requests = {
            "bulk": [
                (self.inactive_RNAP_idx, counts(states["bulk"], self.inactive_RNAP_idx))
            ]
        }

        current_media_id = states["environment"]["media_id"]

        if states["full_chromosomes"]["_entryState"].sum() > 0:
            TU_index, bound_TF = attrs(states["promoters"], ["TU_index", "bound_TF"])

            if self.ppgpp_regulation:
                cell_mass = states["listeners"]["mass"]["cell_mass"] * units.fg
                cell_volume = cell_mass / self.cell_density
                counts_to_molar = 1 / (self.n_avogadro * cell_volume)
                ppgpp_conc = counts(states["bulk"], self.ppgpp_idx) * counts_to_molar

                basal_prob, _ = self.synth_prob(ppgpp_conc, self.copy_number)
                if self.trna_attenuation:
                    basal_prob[self.attenuated_rna_indices] += (
                        self.attenuation_adjustments
                    )

                self.fracActiveRnap = self.get_rnap_active_fraction_from_ppGpp(
                    ppgpp_conc
                )
                ppgpp_scale = basal_prob[TU_index]
                ppgpp_scale[ppgpp_scale == 0] = 1
            else:
                basal_prob = self.basal_prob
                self.fracActiveRnap = self.fracActiveRnapDict[current_media_id]
                ppgpp_scale = 1
                ppgpp_conc = None

            promoter_base_probs = basal_prob[TU_index] + ppgpp_scale * np.multiply(
                self.delta_prob_matrix[TU_index, :], bound_TF
            ).sum(axis=1)

            if len(self.genetic_perturbations) > 0:
                self.promoter_init_probs = promoter_base_probs.copy()
                self._rescale_initiation_probs(
                    self.genetic_perturbations["fixedRnaIdxs"],
                    self.genetic_perturbations["fixedSynthProbs"],
                    TU_index,
                )
                promoter_base_probs = self.promoter_init_probs.copy()

            promoter_base_probs[promoter_base_probs < 0] = 0.0

            sigma_activity = self._get_sigma_activity(
                states, current_media_id, ppgpp_conc=ppgpp_conc
            )
            promoter_sigma_weights = self.promoter_sigma_weights[TU_index, :]
            sigma_modulation = promoter_sigma_weights.dot(sigma_activity)

            self.promoter_init_probs = promoter_base_probs * sigma_modulation

            if self.promoter_init_probs.sum() <= 0:
                self.promoter_init_probs = promoter_base_probs.copy()

            if self.promoter_init_probs.sum() <= 0:
                self.promoter_init_probs = np.ones_like(self.promoter_init_probs)

            self.promoter_init_probs /= self.promoter_init_probs.sum()

            if not self.ppgpp_regulation:
                synthProbFractions = self.rnaSynthProbFractions[current_media_id]

                is_mrna = np.isin(TU_index, self.idx_mRNA)
                is_trna = np.isin(TU_index, self.idx_tRNA)
                is_rrna = np.isin(TU_index, self.idx_rRNA)
                is_rprotein = np.isin(TU_index, self.idx_rprotein)
                is_rnap = np.isin(TU_index, self.idx_rnap)
                is_fixed = is_trna | is_rrna | is_rprotein | is_rnap

                if is_mrna.sum() > 0 and self.promoter_init_probs[is_mrna].sum() > 0:
                    self.promoter_init_probs[is_mrna] *= (
                        synthProbFractions["mRna"] / self.promoter_init_probs[is_mrna].sum()
                    )
                if is_trna.sum() > 0 and self.promoter_init_probs[is_trna].sum() > 0:
                    self.promoter_init_probs[is_trna] *= (
                        synthProbFractions["tRna"] / self.promoter_init_probs[is_trna].sum()
                    )
                if is_rrna.sum() > 0 and self.promoter_init_probs[is_rrna].sum() > 0:
                    self.promoter_init_probs[is_rrna] *= (
                        synthProbFractions["rRna"] / self.promoter_init_probs[is_rrna].sum()
                    )

                self._rescale_initiation_probs(
                    np.concatenate((self.idx_rprotein, self.idx_rnap)),
                    np.concatenate(
                        (
                            self.rnaSynthProbRProtein[current_media_id],
                            self.rnaSynthProbRnaPolymerase[current_media_id],
                        )
                    ),
                    TU_index,
                )

                assert self.promoter_init_probs[is_fixed].sum() < 1.0

                if self.promoter_init_probs[~is_fixed].sum() > 0:
                    scaleTheRestBy = (
                        1.0 - self.promoter_init_probs[is_fixed].sum()
                    ) / self.promoter_init_probs[~is_fixed].sum()
                    self.promoter_init_probs[~is_fixed] *= scaleTheRestBy
        else:
            self.promoter_init_probs = np.zeros(
                states["promoters"]["_entryState"].sum()
            )

        self.rnaPolymeraseElongationRate = self.rnaPolymeraseElongationRateDict[
            current_media_id
        ]
        self.elongation_rates = self.make_elongation_rates(
            self.random_state,
            self.rnaPolymeraseElongationRate.asNumber(units.nt / units.s),
            1,
            self.variable_elongation,
        )
        return requests

    def evolve_state(self, timestep, states):
        update = {
            "listeners": {
                "rna_synth_prob": {
                    "target_rna_synth_prob": np.zeros(self.n_TUs),
                    "actual_rna_synth_prob": np.zeros(self.n_TUs),
                    "tu_is_overcrowded": np.zeros(self.n_TUs, dtype=np.bool_),
                    "total_rna_init": 0,
                    "max_p": 0.0,
                },
                "ribosome_data": {"total_rna_init": 0},
                "rnap_data": {
                    "did_initialize": 0,
                    "rna_init_event": np.zeros(self.n_TUs, dtype=np.int64),
                },
            },
            "active_RNAPs": {},
            "full_chromosomes": {},
            "promoters": {},
            "RNAs": {},
        }

        if len(states["full_chromosomes"]) == 0:
            return update

        TU_index, domain_index_promoters = attrs(
            states["promoters"], ["TU_index", "domain_index"]
        )

        n_promoters = states["promoters"]["_entryState"].sum()
        TU_to_promoter = scipy.sparse.csr_matrix(
            (np.ones(n_promoters), (TU_index, np.arange(n_promoters))),
            shape=(self.n_TUs, n_promoters),
            dtype=np.int8,
        )

        target_TU_synth_probs = TU_to_promoter.dot(self.promoter_init_probs)
        update["listeners"]["rna_synth_prob"]["target_rna_synth_prob"] = (
            target_TU_synth_probs
        )

        self.activationProb = self._calculateActivationProb(
            states["timestep"],
            self.fracActiveRnap,
            self.rnaLengths,
            (units.nt / units.s) * self.elongation_rates,
            target_TU_synth_probs,
        )

        n_RNAPs_to_activate = np.int64(
            self.activationProb * counts(states["bulk"], self.inactive_RNAP_idx)
        )

        if n_RNAPs_to_activate == 0:
            return update

        max_p = (
            self.rnaPolymeraseElongationRate
            / self.active_rnap_footprint_size
            * (units.s)
            * states["timestep"]
            / n_RNAPs_to_activate
        ).asNumber()
        update["listeners"]["rna_synth_prob"]["max_p"] = max_p
        is_overcrowded = self.promoter_init_probs > max_p

        while np.any(self.promoter_init_probs > max_p):
            self.promoter_init_probs[is_overcrowded] = max_p
            scale_the_rest_by = (
                1.0 - self.promoter_init_probs[is_overcrowded].sum()
            ) / self.promoter_init_probs[~is_overcrowded].sum()
            self.promoter_init_probs[~is_overcrowded] *= scale_the_rest_by
            is_overcrowded |= self.promoter_init_probs > max_p

        actual_TU_synth_probs = TU_to_promoter.dot(self.promoter_init_probs)
        tu_is_overcrowded = TU_to_promoter.dot(is_overcrowded).astype(bool)
        update["listeners"]["rna_synth_prob"]["actual_rna_synth_prob"] = (
            actual_TU_synth_probs
        )
        update["listeners"]["rna_synth_prob"]["tu_is_overcrowded"] = tu_is_overcrowded

        n_initiations = self.random_state.multinomial(
            n_RNAPs_to_activate, self.promoter_init_probs
        )

        TU_index_partial_RNAs = np.repeat(TU_index, n_initiations)
        domain_index_rnap = np.repeat(domain_index_promoters, n_initiations)

        coordinates = self.replication_coordinate[TU_index_partial_RNAs]
        is_forward = self.transcription_direction[TU_index_partial_RNAs]

        RNAP_indexes = create_unique_indices(n_RNAPs_to_activate, states["RNAs"])
        update["active_RNAPs"].update(
            {
                "add": {
                    "unique_index": RNAP_indexes,
                    "domain_index": domain_index_rnap,
                    "coordinates": coordinates,
                    "is_forward": is_forward,
                }
            }
        )

        update["bulk"] = [(self.inactive_RNAP_idx, -n_initiations.sum())]

        is_mRNA = np.isin(TU_index_partial_RNAs, self.idx_mRNA)
        update["RNAs"].update(
            {
                "add": {
                    "TU_index": TU_index_partial_RNAs,
                    "transcript_length": np.zeros(cast(int, n_RNAPs_to_activate)),
                    "is_mRNA": is_mRNA,
                    "is_full_transcript": np.zeros(
                        cast(int, n_RNAPs_to_activate), dtype=bool
                    ),
                    "can_translate": is_mRNA,
                    "RNAP_index": RNAP_indexes,
                }
            }
        )

        rna_init_event = TU_to_promoter.dot(n_initiations)
        rRNA_initiations = rna_init_event[self.idx_rRNA]

        update["listeners"]["ribosome_data"] = {
            "rRNA_initiated_TU": rRNA_initiations.astype(int),
            "rRNA_init_prob_TU": rRNA_initiations / float(n_RNAPs_to_activate),
            "total_rna_init": n_RNAPs_to_activate,
        }

        update["listeners"]["rnap_data"] = {
            "did_initialize": n_RNAPs_to_activate,
            "rna_init_event": rna_init_event.astype(np.int64),
        }

        update["listeners"]["rna_synth_prob"]["total_rna_init"] = n_RNAPs_to_activate

        return update

    def _calculateActivationProb(
        self,
        timestep,
        fracActiveRnap,
        rnaLengths,
        rnaPolymeraseElongationRates,
        synthProb,
    ):
        allTranscriptionTimes = 1.0 / rnaPolymeraseElongationRates * rnaLengths
        timesteps = (1.0 / (timestep * units.s) * allTranscriptionTimes).asNumber()
        allTranscriptionTimestepCounts = np.ceil(timesteps)
        averageTranscriptionTimestepCounts = np.dot(
            synthProb, allTranscriptionTimestepCounts
        )
        expectedTerminationRate = 1.0 / averageTranscriptionTimestepCounts

        allFractionTimeInactive = (
            1
            - (1.0 / (timestep * units.s) * allTranscriptionTimes).asNumber()
            / allTranscriptionTimestepCounts
        )
        averageFractionTimeInactive = np.dot(allFractionTimeInactive, synthProb)
        effectiveFracActiveRnap = fracActiveRnap / (1 - averageFractionTimeInactive)

        activation_prob = (
            effectiveFracActiveRnap
            * expectedTerminationRate
            / (1 - effectiveFracActiveRnap)
        )

        if activation_prob > 1:
            activation_prob = 1

        return activation_prob

    def _rescale_initiation_probs(self, fixed_indexes, fixed_synth_probs, TU_index):
        for idx, synth_prob in zip(fixed_indexes, fixed_synth_probs):
            fixed_mask = TU_index == idx
            if fixed_mask.sum() > 0:
                self.promoter_init_probs[fixed_mask] = synth_prob / fixed_mask.sum()


def make_toy_rna_data():
    return UnitStructArray(
        np.array(
            [
                (
                    "16SrRNA",
                    0.002,
                    45,
                    [10, 11, 12, 12],
                    13500,
                    False,
                    False,
                    True,
                    False,
                    False,
                    True,
                    False,
                    False,
                    False,
                    "16SrRNA",
                    2e-4,
                    0,
                    True,
                ),
                (
                    "23SrRNA",
                    0.002,
                    450,
                    [100, 110, 120, 120],
                    135000,
                    False,
                    False,
                    True,
                    False,
                    True,
                    False,
                    False,
                    False,
                    False,
                    "23SrRNA",
                    2e-4,
                    1000,
                    True,
                ),
                (
                    "5SrRNA",
                    0.002,
                    600,
                    [150, 150, 150, 150],
                    180000,
                    False,
                    False,
                    True,
                    False,
                    False,
                    False,
                    True,
                    False,
                    False,
                    "5SrRNA",
                    2e-4,
                    2000,
                    True,
                ),
                (
                    "rProtein",
                    0.002,
                    700,
                    [175, 175, 175, 175],
                    210000,
                    True,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    True,
                    False,
                    "rProtein",
                    2e-4,
                    3000,
                    False,
                ),
                (
                    "RNAP",
                    0.002,
                    800,
                    [200, 200, 200, 200],
                    240000,
                    True,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    True,
                    "RNAP",
                    2e-4,
                    4000,
                    False,
                ),
                (
                    "housekeepingA",
                    0.002,
                    900,
                    [225, 225, 225, 225],
                    270000,
                    True,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    "housekeepingA",
                    2e-4,
                    5000,
                    True,
                ),
                (
                    "housekeepingB",
                    0.002,
                    1200,
                    [300, 300, 300, 300],
                    360000,
                    True,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    "housekeepingB",
                    2e-4,
                    6000,
                    False,
                ),
                (
                    "stressA",
                    0.002,
                    1400,
                    [350, 350, 350, 350],
                    420000,
                    True,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    "stressA",
                    2e-4,
                    7000,
                    False,
                ),
                (
                    "stressB",
                    0.002,
                    1600,
                    [400, 400, 400, 400],
                    480000,
                    True,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    "stressB",
                    2e-4,
                    8000,
                    True,
                ),
            ],
            dtype=[
                ("id", "<U20"),
                ("deg_rate", "<f8"),
                ("length", "<i8"),
                ("counts_ACGU", "<i8", (4,)),
                ("mw", "<f8"),
                ("is_mRNA", "?"),
                ("is_miscRNA", "?"),
                ("is_rRNA", "?"),
                ("is_tRNA", "?"),
                ("is_23S_rRNA", "?"),
                ("is_16S_rRNA", "?"),
                ("is_5S_rRNA", "?"),
                ("is_ribosomal_protein", "?"),
                ("is_RNAP", "?"),
                ("gene_id", "<U20"),
                ("Km_endoRNase", "<f8"),
                ("replication_coordinate", "<i8"),
                ("direction", "?"),
            ],
        ),
        {
            "id": None,
            "deg_rate": 1.0 / units.s,
            "length": units.nt,
            "counts_ACGU": units.nt,
            "mw": units.g / units.mol,
            "is_mRNA": None,
            "is_miscRNA": None,
            "is_rRNA": None,
            "is_tRNA": None,
            "is_23S_rRNA": None,
            "is_16S_rRNA": None,
            "is_5S_rRNA": None,
            "is_ribosomal_protein": None,
            "is_RNAP": None,
            "gene_id": None,
            "Km_endoRNase": units.mol / units.L,
            "replication_coordinate": None,
            "direction": None,
        },
    )


def make_elongation_rates(random, base, time_step, variable_elongation=False):
    size = 9
    lengths = time_step * np.full(size, base, dtype=np.int64)
    lengths = stochasticRound(random, lengths) if random is not None else np.round(lengths)
    return lengths.astype(np.int64)


def build_sigma_test_config(condition="housekeeping"):
    rna_data = make_toy_rna_data()

    # Two sigma factors in toy model
    sigma_factor_ids = ["RPO70-SIGMA[c]", "RPOS-SIGMA[c]"]
    sigma_factor_names = ["RpoD", "RpoS"]

    # Relative affinities: RpoD stronger than RpoS by default
    sigma_binding_affinities = np.array([1.0, 0.35])

    # TU x sigma weights
    # first 5 mostly growth / core / housekeeping
    # last 2 are strongly stress-associated
    promoter_sigma_weights = np.array(
        [
            [0.95, 0.05],  # 16SrRNA
            [0.95, 0.05],  # 23SrRNA
            [0.95, 0.05],  # 5SrRNA
            [0.90, 0.10],  # rProtein
            [0.90, 0.10],  # RNAP
            [0.85, 0.15],  # housekeepingA
            [0.80, 0.20],  # housekeepingB
            [0.20, 0.80],  # stressA
            [0.10, 0.90],  # stressB
        ],
        dtype=np.float64,
    )

    if condition == "housekeeping":
        bulk_sigma70 = 120
        bulk_sigmaS = 8
        bulk_crl = 0
        seed = 0
    elif condition == "stress":
        bulk_sigma70 = 70
        bulk_sigmaS = 60
        bulk_crl = 25
        seed = 1
    else:
        raise ValueError(f"Unknown condition: {condition}")

    test_config = {
        "fracActiveRnapDict": {"minimal": 0.2},
        "rnaLengths": np.array([x[2] for x in rna_data.fullArray()]),
        "rnaPolymeraseElongationRateDict": {"minimal": 50 * units.nt / units.s},
        "make_elongation_rates": make_elongation_rates,
        "basal_prob": np.array(
            [1e-7, 1e-7, 1e-7, 1e-7, 1e-6, 2e-6, 2e-6, 2e-6, 2e-6]
        ),
        "delta_prob": {
            "deltaV": [-1e-3, -1e-5, -1e-6, 1e-7, 1e-6, 1e-6, 1e-5],
            "deltaI": [0, 1, 2, 3, 4, 5, 6],
            "deltaJ": [0, 1, 2, 3, 0, 1, 2],
            "shape": (9, 4),
        },
        "rna_data": rna_data,
        "idx_rRNA": np.array([0, 1, 2]),
        "idx_mRNA": np.array([3, 4, 5, 6, 7, 8]),
        "idx_tRNA": np.array([], dtype=int),
        "idx_rprotein": np.array([3]),
        "idx_rnap": np.array([4]),
        "rnaSynthProbFractions": {"minimal": {"mRna": 0.85, "tRna": 0.0, "rRna": 0.15}},
        "rnaSynthProbRProtein": {"minimal": np.array([0.06])},
        "rnaSynthProbRnaPolymerase": {"minimal": np.array([0.04])},
        "replication_coordinate": np.array([x[-2] for x in rna_data.fullArray()]),
        "transcription_direction": np.array([x[-1] for x in rna_data.fullArray()]),
        "inactive_RNAP": "APORNAP-CPLX[c]",
        "seed": seed,
        "time_step": 2,
        # sigma layer
        "sigma_factor_ids": sigma_factor_ids,
        "sigma_factor_names": sigma_factor_names,
        "sigma_binding_affinities": sigma_binding_affinities,
        "promoter_sigma_weights": promoter_sigma_weights,
        "sigma_activity_scaling": np.array([1.0, 1.0]),
        "sigma_ppgpp_sensitivity": np.array([0.0, 0.0]),
        "use_crl": True,
        "crl": "CRL[c]",
        "crl_target_sigma": "RpoS",
        "crl_boost": 0.03,
        # extra initial bulk values
        "_toy_bulk_sigma70": bulk_sigma70,
        "_toy_bulk_sigmaS": bulk_sigmaS,
        "_toy_bulk_crl": bulk_crl,
    }

    return test_config, rna_data


def make_initial_state(config, rna_data):
    submass_dtypes = [
        ("massDiff_DNA", "<f8"),
        ("massDiff_mRNA", "<f8"),
        ("massDiff_metabolite", "<f8"),
        ("massDiff_miscRNA", "<f8"),
        ("massDiff_nonspecific_RNA", "<f8"),
        ("massDiff_protein", "<f8"),
        ("massDiff_rRNA", "<f8"),
        ("massDiff_tRNA", "<f8"),
        ("massDiff_water", "<f8"),
    ]
    chromosome_dtypes = [
        ("_entryState", "i1"),
        ("_globalIndex", "<i8"),
        ("division_time", "<f8"),
        ("domain_index", "<i4"),
        ("has_triggered_division", "?"),
        ("unique_index", "<i8"),
    ]
    rna_dtypes = [
        ("RNAP_index", "<i8"),
        ("TU_index", "<i8"),
        ("_entryState", "i1"),
        ("_globalIndex", "<i8"),
        ("can_translate", "?"),
        ("is_full_transcript", "?"),
        ("is_mRNA", "?"),
        ("unique_index", "<i8"),
        ("transcript_length", "<i8"),
    ]
    active_rnap_dtypes = [
        ("_entryState", "i1"),
        ("_globalIndex", "<i8"),
        ("coordinates", "<i8"),
        ("is_forward", "?"),
        ("domain_index", "<i4"),
        ("unique_index", "<i8"),
    ]
    promoter_dtypes = [
        ("TU_index", "<i8"),
        ("_entryState", "i1"),
        ("_globalIndex", "<i8"),
        ("bound_TF", "?", (4,)),
        ("coordinates", "<i8"),
        ("domain_index", "<i4"),
        ("unique_index", "<i8"),
    ]

    initial_state = {
        "environment": {"media_id": "minimal"},
        "bulk": np.array(
            [
                ("APORNAP-CPLX[c]", 1000),
                ("GUANOSINE-5DP-3DP[c]", 0),
                ("ppGpp", 0),
                ("RPO70-SIGMA[c]", config["_toy_bulk_sigma70"]),
                ("RPOS-SIGMA[c]", config["_toy_bulk_sigmaS"]),
                ("CRL[c]", config["_toy_bulk_crl"]),
            ],
            dtype=[("id", "U40"), ("count", int)],
        ),
        "listeners": {"mass": {"cell_mass": 1000, "dry_mass": 350}},
    }

    unique_state = {
        "full_chromosome": MetadataArray(
            np.array(
                [
                    (1, 0, 0, 0, False, 0) + (0,) * 9,
                ],
                dtype=chromosome_dtypes + submass_dtypes,
            ),
            1,
        ),
        "promoter": MetadataArray(
            np.array(
                [
                    (i, 1, i, [False] * 4, subdata["replication_coordinate"], 0, i)
                    + (0,) * 9
                    for i, subdata in enumerate(rna_data)
                ],
                dtype=promoter_dtypes + submass_dtypes,
            ),
            len(rna_data),
        ),
        "RNA": MetadataArray(np.array([], dtype=rna_dtypes + submass_dtypes), 0),
        "active_RNAP": MetadataArray(
            np.array([], dtype=active_rnap_dtypes + submass_dtypes), 0
        ),
    }
    initial_state["unique"] = unique_state
    return initial_state


def test_transcript_initiation_sigma(condition="housekeeping", return_data=False):
    config, rna_data = build_sigma_test_config(condition=condition)
    transcript_initiation = TranscriptInitiationSigma(config)

    initial_state = make_initial_state(config, rna_data)
    settings = {"total_time": 100, "initial_state": initial_state, "topology": TOPOLOGY}
    data = simulate_process(transcript_initiation, settings)

    bulk_timeseries = np.array(data["bulk"])
    inactive_RNAP = bulk_timeseries[:, 0]
    d_inactive_RNAP = inactive_RNAP[1:] - inactive_RNAP[:-1]
    d_active_RNAP = np.array(data["listeners"]["rnap_data"]["did_initialize"][1:])
    inits_by_TU = np.stack(data["listeners"]["rnap_data"]["rna_init_event"][1:])

    assert monotonically_decreasing(inactive_RNAP), (
        "Inactive RNAPs are not monotonically decreasing"
    )
    assert all_nonnegative(inactive_RNAP), "Inactive RNAPs fall below zero"
    assert all_nonnegative(inits_by_TU), "Negative initiations (!?)"
    assert all_nonnegative(d_active_RNAP), "One or more timesteps has decrease in active RNAPs"

    np.testing.assert_array_equal(
        -d_inactive_RNAP,
        d_active_RNAP,
        "Depletion of inactive RNAPs does not match counts of RNAPs activated.",
    )

    if return_data:
        return config, data


def extract_summary(config, data):
    inits_by_TU = np.stack(data["listeners"]["rnap_data"]["rna_init_event"][1:])
    total_by_tu = np.sum(inits_by_TU, axis=0).astype(float)
    total = total_by_tu.sum()
    if total > 0:
        frac_by_tu = total_by_tu / total
    else:
        frac_by_tu = np.zeros_like(total_by_tu)

    names = [x["id"] for x in config["rna_data"]]
    return names, total_by_tu, frac_by_tu


def plot_condition_comparison(config_house, data_house, config_stress, data_stress):
    os.makedirs("out/migration", exist_ok=True)

    names_h, total_h, frac_h = extract_summary(config_house, data_house)
    names_s, total_s, frac_s = extract_summary(config_stress, data_stress)

    assert names_h == names_s
    names = names_h
    x = np.arange(len(names))
    width = 0.38

    plt.figure(figsize=(12, 5))
    plt.bar(x - width / 2, frac_h, width=width, label="Housekeeping")
    plt.bar(x + width / 2, frac_s, width=width, label="Stress")
    plt.xticks(x, names, rotation=45, ha="right")
    plt.ylabel("Fraction of total initiation events")
    plt.title("Sigma-aware transcript initiation: housekeeping vs stress")
    plt.legend()
    plt.tight_layout()
    plt.savefig("out/migration/transcript_initiation_sigma_demo.png", dpi=200)
    plt.close()


def plot_timecourses(config, data, label):
    os.makedirs("out/migration", exist_ok=True)

    inits_by_TU = np.stack(data["listeners"]["rnap_data"]["rna_init_event"][1:])
    synth_probs = np.array(data["listeners"]["rna_synth_prob"]["actual_rna_synth_prob"][1:])
    time = np.array(data["time"][1:])
    timestep = config["time_step"]

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 1, 1)
    prev = np.zeros(len(time))
    for tu in range(synth_probs.shape[1]):
        plt.bar(time, synth_probs[:, tu], bottom=prev, width=timestep)
        prev += synth_probs[:, tu]
    plt.xlabel("Time (s)")
    plt.ylabel("Synthesis probability")
    plt.title(f"Theoretical synthesis probabilities over time: {label}")

    plt.subplot(2, 1, 2)
    prev = np.zeros(len(time))
    for tu in range(inits_by_TU.shape[1]):
        plt.bar(time, inits_by_TU[:, tu], bottom=prev, width=timestep)
        prev += inits_by_TU[:, tu]
    plt.xlabel("Time (s)")
    plt.ylabel("Initiation counts")
    plt.title(f"Initiation events over time: {label}")

    plt.tight_layout()
    plt.savefig(
        f"out/migration/transcript_initiation_sigma_probabilities_{label}.png",
        dpi=200,
    )
    plt.close()


def main():
    config_house, data_house = test_transcript_initiation_sigma(
        condition="housekeeping", return_data=True
    )
    config_stress, data_stress = test_transcript_initiation_sigma(
        condition="stress", return_data=True
    )

    plot_condition_comparison(config_house, data_house, config_stress, data_stress)
    plot_timecourses(config_house, data_house, "housekeeping")
    plot_timecourses(config_stress, data_stress, "stress")

    names_h, total_h, frac_h = extract_summary(config_house, data_house)
    _, total_s, frac_s = extract_summary(config_stress, data_stress)

    print("\nTU initiation fractions")
    print("=" * 60)
    print(f"{'TU':20s} {'Housekeeping':>15s} {'Stress':>15s}")
    print("-" * 60)
    for name, fh, fs in zip(names_h, frac_h, frac_s):
        print(f"{name:20s} {fh:15.4f} {fs:15.4f}")

    print("\nSaved plots:")
    print("  out/migration/transcript_initiation_sigma_demo.png")
    print("  out/migration/transcript_initiation_sigma_probabilities_housekeeping.png")
    print("  out/migration/transcript_initiation_sigma_probabilities_stress.png")


if __name__ == "__main__":
    main()