"""
=============================================
Transcript Initiation with Sigma Competition
=============================================

Exact replicate of the original TranscriptInitiation process with one
addition: sigma factor competition between RpoD (sigma-70) and RpoS
(sigma-38) using the Mauri & Klumpp (2014) quasi-steady-state model.

Reference
---------
Mauri M, Klumpp S (2014) A Model for Sigma Factor Competition in Bacterial
Cells. PLoS Comput Biol 10(10): e1003845.

What is added vs the original
------------------------------
- Two new parameters: K_E70_nM, K_ES_nM  (dissociation constants, nM)
- Two new parameters: rpod_id, rpos_id   (bulk molecule IDs)
- promoter_sigma_weights  (n_TUs x 2) — per-TU [w_RpoD, w_RpoS] preference
- rpos_target_tu_indices  — shortcut to mark RpoS-dependent TUs
- After the original calculate_request() builds promoter_init_probs, the
  sigma competition layer scales them by the holoenzyme fraction vector
  [f_RpoD, f_RpoS] solved from the Mauri & Klumpp equilibrium equations.

Everything else — ports_schema, evolve_state, _calculateActivationProb,
_rescale_initiation_probs, test harness, plot — is identical to the original.
"""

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


# ---------------------------------------------------------------------------
# Mauri & Klumpp (2014) equilibrium solver  (Eq. 3-8 of the paper)
# ---------------------------------------------------------------------------

def _solve_holoenzyme_single(E: float, s: float, K: float) -> float:
    """[Es] for one sigma factor competing alone (Eq. 3)."""
    disc = max((K + E + s) ** 2 - 4.0 * E * s, 0.0)
    return 0.5 * (K + E + s - np.sqrt(disc))


def _solve_two_sigma(E: float, s70: float, sS: float,
                     K70: float, KS: float,
                     max_iter: int = 200, tol: float = 1e-6):
    """Solve [E*RpoD] and [E*RpoS] under competition (Eq. 4-8).

    Uses an alternating fixed-point iteration that converges quickly
    because the two equations are coupled only through E_free.
    """
    if E <= 0 or (s70 <= 0 and sS <= 0):
        return 0.0, 0.0
    # Initial guess: proportional split
    tot = s70 + sS
    Es70 = _solve_holoenzyme_single(E, s70, K70) * s70 / tot
    EsS  = _solve_holoenzyme_single(E, sS,  KS)  * sS  / tot
    for _ in range(max_iter):
        p70, pS = Es70, EsS
        Es70 = min(_solve_holoenzyme_single(max(0.0, E - EsS),  s70, K70),
                   E - EsS, s70)
        EsS  = min(_solve_holoenzyme_single(max(0.0, E - Es70), sS,  KS),
                   E - Es70, sS)
        Es70 = max(0.0, Es70)
        EsS  = max(0.0, EsS)
        if abs(Es70 - p70) + abs(EsS - pS) < tol:
            break
    return Es70, EsS


def sigma_holoenzyme_fractions(E: float, s70: float, sS: float,
                                K70: float, KS: float) -> np.ndarray:
    """Return normalised [f_RpoD, f_RpoS] holoenzyme fractions."""
    Es70, EsS = _solve_two_sigma(E, s70, sS, K70, KS)
    total = Es70 + EsS
    if total <= 0.0:
        return np.array([1.0, 0.0])   # fallback: RpoD-only
    return np.array([Es70 / total, EsS / total])


# ---------------------------------------------------------------------------
# Process
# ---------------------------------------------------------------------------

class TranscriptInitiationSigma(PartitionedProcess):
    """Transcript Initiation with Mauri & Klumpp sigma factor competition.

    Identical to the original TranscriptInitiation in every way except that
    promoter_init_probs are scaled by the sigma holoenzyme fraction vector
    after the original probability calculation.
    """

    name = NAME
    topology = TOPOLOGY
    defaults = {
        # ---- original parameters (unchanged) ----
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
        "trna_attenuation": False,
        "attenuated_rna_indices": np.array([]),
        "attenuation_adjustments": np.array([]),
        "seed": 0,
        "emit_unique": False,
        # ---- sigma competition parameters (new) ----
        # Molecule IDs in the bulk store
        "rpod_id": "RPOD-MONOMER[c]",
        "rpos_id": "RPOS-MONOMER[c]",
        # Dissociation constants (nM) — Mauri & Klumpp 2014 Table 1/2
        # K_E70 = 1 nM (strong housekeeping binding, Table 1 default)
        # K_ES  = 20 nM (alternative sigma, Fig. 6 stringent response params)
        "K_E70_nM": 1.0,
        "K_ES_nM": 20.0,
        # Per-TU sigma preference weights [w_RpoD, w_RpoS], shape (n_TUs, 2)
        # Empty → auto-build: all RpoD unless listed in rpos_target_tu_indices
        "promoter_sigma_weights": np.array([]),
        # Convenience: indices of RpoS-dependent TUs
        "rpos_target_tu_indices": np.array([], dtype=int),
    }

    def __init__(self, parameters=None):
        super().__init__(parameters)

        # ---- original init (verbatim) ----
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

        self.seed = self.parameters["seed"]
        self.random_state = np.random.RandomState(seed=self.seed)

        self.ppgpp_idx = None   # resolved lazily

        # ---- sigma competition init (new) ----
        self.rpod_id = self.parameters["rpod_id"]
        self.rpos_id = self.parameters["rpos_id"]
        self._K_E70_nM = float(self.parameters["K_E70_nM"])
        self._K_ES_nM  = float(self.parameters["K_ES_nM"])
        self.rpos_target_tu_indices = np.asarray(
            self.parameters["rpos_target_tu_indices"], dtype=int
        )
        raw_w = np.asarray(self.parameters["promoter_sigma_weights"], dtype=np.float64)
        self._sigma_weights = self._build_sigma_weights(raw_w)
        self._rpod_idx = None
        self._rpos_idx = None
        self.last_sigma_fractions = np.array([1.0, 0.0])

    # ------------------------------------------------------------------
    # Sigma helpers
    # ------------------------------------------------------------------

    def _build_sigma_weights(self, raw: np.ndarray) -> np.ndarray:
        if raw.size > 0:
            assert raw.shape == (self.n_TUs, 2)
            w = raw.copy()
        else:
            w = np.zeros((self.n_TUs, 2), dtype=np.float64)
            w[:, 0] = 1.0
            if self.rpos_target_tu_indices.size > 0:
                valid = self.rpos_target_tu_indices[
                    self.rpos_target_tu_indices < self.n_TUs
                ]
                w[valid, 0] = 0.0
                w[valid, 1] = 1.0
        row_sums = w.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return w / row_sums

    def _nM_to_molecules(self, K_nM: float, states) -> float:
        """Convert nM dissociation constant to molecule-count units."""
        cell_mass   = states["listeners"]["mass"]["cell_mass"] * units.fg
        cell_volume = cell_mass / self.cell_density
        return float(
            (1e-9 * units.mol / units.L * self.n_avogadro * cell_volume).asNumber()
        ) * K_nM

    def _apply_sigma_competition(self, TU_index: np.ndarray, states) -> None:
        """Scale self.promoter_init_probs by sigma holoenzyme fractions.

        Implements Mauri & Klumpp (2014) Eq. 3-8:
          1. Read RpoD and RpoS counts from bulk (fall back to defaults if absent)
          2. Convert K_nM to molecule units using cell volume
          3. Solve equilibrium holoenzyme fractions
          4. Weight per-promoter probs by [w_RpoD, w_RpoS] · [f_RpoD, f_RpoS]
          5. Re-normalise
        """
        E_total = float(counts(states["bulk"], self.inactive_RNAP_idx))
        s70 = (float(counts(states["bulk"], self._rpod_idx))
               if self._rpod_idx is not None else 5700.0)
        sS  = (float(counts(states["bulk"], self._rpos_idx))
               if self._rpos_idx is not None else 0.0)

        K70 = self._nM_to_molecules(self._K_E70_nM, states)
        KS  = self._nM_to_molecules(self._K_ES_nM,  states)

        fractions = sigma_holoenzyme_fractions(E_total, s70, sS, K70, KS)
        self.last_sigma_fractions = fractions

        # per-promoter modulation: dot(weights[TU_index], fractions)
        modulation = self._sigma_weights[TU_index, :].dot(fractions)
        self.promoter_init_probs *= modulation

        prob_sum = self.promoter_init_probs.sum()
        if prob_sum > 0.0:
            self.promoter_init_probs /= prob_sum
        else:
            n = len(self.promoter_init_probs)
            self.promoter_init_probs = np.ones(n) / n

    # ------------------------------------------------------------------
    # ports_schema — identical to original
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # calculate_request — original logic + sigma competition at the end
    # ------------------------------------------------------------------

    def calculate_request(self, timestep, states):
        # At first update, convert all strings to indices
        if self.ppgpp_idx is None:
            bulk_ids = states["bulk"]["id"]
            self.ppgpp_idx = bulk_name_to_idx(self.ppgpp, bulk_ids)
            self.inactive_RNAP_idx = bulk_name_to_idx(self.inactive_RNAP, bulk_ids)
            # sigma indices (None if molecule absent from this sim_data)
            def _safe(mol_id):
                try:
                    return bulk_name_to_idx(mol_id, bulk_ids)
                except Exception:
                    return None
            self._rpod_idx = _safe(self.rpod_id)
            self._rpos_idx = _safe(self.rpos_id)

        # Get all inactive RNA polymerases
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

            # Original probability calculation (verbatim)
            self.promoter_init_probs = basal_prob[TU_index] + ppgpp_scale * np.multiply(
                self.delta_prob_matrix[TU_index, :], bound_TF
            ).sum(axis=1)

            if len(self.genetic_perturbations) > 0:
                self._rescale_initiation_probs(
                    self.genetic_perturbations["fixedRnaIdxs"],
                    self.genetic_perturbations["fixedSynthProbs"],
                    TU_index,
                )

            self.promoter_init_probs[self.promoter_init_probs < 0] = 0.0
            self.promoter_init_probs /= self.promoter_init_probs.sum()

            if not self.ppgpp_regulation:
                synthProbFractions = self.rnaSynthProbFractions[current_media_id]

                is_mrna = np.isin(TU_index, self.idx_mRNA)
                is_trna = np.isin(TU_index, self.idx_tRNA)
                is_rrna = np.isin(TU_index, self.idx_rRNA)
                is_rprotein = np.isin(TU_index, self.idx_rprotein)
                is_rnap = np.isin(TU_index, self.idx_rnap)
                is_fixed = is_trna | is_rrna | is_rprotein | is_rnap

                self.promoter_init_probs[is_mrna] *= (
                    synthProbFractions["mRna"] / self.promoter_init_probs[is_mrna].sum()
                )
                self.promoter_init_probs[is_trna] *= (
                    synthProbFractions["tRna"] / self.promoter_init_probs[is_trna].sum()
                )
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

                scaleTheRestBy = (
                    1.0 - self.promoter_init_probs[is_fixed].sum()
                ) / self.promoter_init_probs[~is_fixed].sum()
                self.promoter_init_probs[~is_fixed] *= scaleTheRestBy

            # ---- sigma competition (new, applied after original logic) ----
            self._apply_sigma_competition(TU_index, states)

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

    # ------------------------------------------------------------------
    # evolve_state — identical to original
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # helpers — identical to original
    # ------------------------------------------------------------------

    def _calculateActivationProb(self, timestep, fracActiveRnap, rnaLengths,
                                  rnaPolymeraseElongationRates, synthProb):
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
            self.promoter_init_probs[fixed_mask] = synth_prob / fixed_mask.sum()


# ---------------------------------------------------------------------------
# Test harness — identical to original transcript_initiation.py
# ---------------------------------------------------------------------------

def test_transcript_initiation_sigma(return_data=False):
    def make_elongation_rates(random, base, time_step, variable_elongation=False):
        size = 9
        lengths = time_step * np.full(size, base, dtype=np.int64)
        lengths = stochasticRound(random, lengths) if random else np.round(lengths)
        return lengths.astype(np.int64)

    rna_data = UnitStructArray(
        np.array(
            [
                ("16SrRNA",  0.002,   45, [10,  11,  12,  12],    13500, False, False, True,  False, False, True,  False, False, False, "16SrRNA",  2e-4,    0, True),
                ("23SrRNA",  0.002,  450, [100, 110, 120, 120],  135000, False, False, True,  False, True,  False, False, False, False, "23SrRNA",  2e-4, 1000, True),
                ("5SrRNA",   0.002,  600, [150, 150, 150, 150],  180000, False, False, True,  False, False, False, True,  False, False, "5SrRNA",   2e-4, 2000, True),
                ("rProtein", 0.002,  700, [175, 175, 175, 175],  210000, True,  False, False, False, False, False, False, True,  False, "rProtein", 2e-4, 3000, False),
                ("RNAP",     0.002,  800, [200, 200, 200, 200],  240000, True,  False, False, False, False, False, False, False, True,  "RNAP",     2e-4, 4000, False),
                ("miscProt", 0.002,  900, [225, 225, 225, 225],  270000, True,  False, False, False, False, False, False, False, False, "miscProt", 2e-4, 5000, True),
                ("tRNA1",    0.002, 1200, [300, 300, 300, 300],  360000, False, False, False, True,  False, False, False, False, False, "tRNA1",    2e-4, 6000, False),
                ("tRNA2",    0.002, 4000, [1000,1000,1000,1000],1200000, False, False, False, True,  False, False, False, False, False, "tRNA2",    2e-4, 7000, False),
                ("tRNA3",    0.002, 7000, [1750,1750,1750,1750],2100000, False, False, False, True,  False, False, False, False, False, "tRNA3",    2e-4, 8000, True),
            ],
            dtype=[
                ("id", "<U15"), ("deg_rate", "<f8"), ("length", "<i8"),
                ("counts_ACGU", "<i8", (4,)), ("mw", "<f8"),
                ("is_mRNA", "?"), ("is_miscRNA", "?"), ("is_rRNA", "?"),
                ("is_tRNA", "?"), ("is_23S_rRNA", "?"), ("is_16S_rRNA", "?"),
                ("is_5S_rRNA", "?"), ("is_ribosomal_protein", "?"), ("is_RNAP", "?"),
                ("gene_id", "<U8"), ("Km_endoRNase", "<f8"),
                ("replication_coordinate", "<i8"), ("direction", "?"),
            ],
        ),
        {
            "id": None, "deg_rate": 1.0 / units.s, "length": units.nt,
            "counts_ACGU": units.nt, "mw": units.g / units.mol,
            "is_mRNA": None, "is_miscRNA": None, "is_rRNA": None, "is_tRNA": None,
            "is_23S_rRNA": None, "is_16S_rRNA": None, "is_5S_rRNA": None,
            "is_ribosomal_protein": None, "is_RNAP": None, "gene_id": None,
            "Km_endoRNase": units.mol / units.L,
            "replication_coordinate": None, "direction": None,
        },
    )

    test_config = {
        "fracActiveRnapDict": {"minimal": 0.2},
        "rnaLengths": np.array([x[2] for x in rna_data.fullArray()]),
        "rnaPolymeraseElongationRateDict": {"minimal": 50 * units.nt / units.s},
        "make_elongation_rates": make_elongation_rates,
        "basal_prob": np.array([1e-7, 1e-7, 1e-7, 1e-7, 1e-6, 1e-6, 1e-6, 1e-5, 1e-5]),
        "delta_prob": {
            "deltaV": [-1e-3, -1e-5, -1e-6, 1e-7, 1e-6, 1e-6, 1e-5],
            "deltaI": [0, 1, 2, 3, 4, 5, 6],
            "deltaJ": [0, 1, 2, 3, 0, 1, 2],
            "shape": (9, 4),
        },
        "rna_data": rna_data,
        "idx_16SrRNA": np.array([0]),
        "idx_23SrRNA": np.array([1]),
        "idx_5SrRNA":  np.array([2]),
        "idx_rRNA":    np.array([0, 1, 2]),
        "idx_mRNA":    np.array([3, 4, 5]),
        "idx_tRNA":    np.array([6, 7, 8]),
        "idx_rprotein": np.array([3]),
        "idx_rnap":    np.array([4]),
        "rnaSynthProbFractions": {"minimal": {"mRna": 0.25, "tRna": 0.6, "rRna": 0.15}},
        "rnaSynthProbRProtein": {"minimal": np.array([0.06])},
        "rnaSynthProbRnaPolymerase": {"minimal": np.array([0.04])},
        "replication_coordinate": np.array([x[-2] for x in rna_data.fullArray()]),
        "transcription_direction": np.array([x[-1] for x in rna_data.fullArray()]),
        "inactive_RNAP": "APORNAP-CPLX[c]",
        "seed": 0,
        "time_step": 2,
        # sigma competition — RpoD-only by default (matches original behaviour)
        "K_E70_nM": 1.0,
        "K_ES_nM": 20.0,
        "rpod_id": "RPOD-MONOMER[c]",
        "rpos_id": "RPOS-MONOMER[c]",
    }

    process = TranscriptInitiationSigma(test_config)

    submass_dtypes = [
        ("massDiff_DNA", "<f8"), ("massDiff_mRNA", "<f8"),
        ("massDiff_metabolite", "<f8"), ("massDiff_miscRNA", "<f8"),
        ("massDiff_nonspecific_RNA", "<f8"), ("massDiff_protein", "<f8"),
        ("massDiff_rRNA", "<f8"), ("massDiff_tRNA", "<f8"),
        ("massDiff_water", "<f8"),
    ]
    chromosome_dtypes = [
        ("_entryState", "i1"), ("_globalIndex", "<i8"),
        ("division_time", "<f8"), ("domain_index", "<i4"),
        ("has_triggered_division", "?"), ("unique_index", "<i8"),
    ]
    rna_dtypes = [
        ("RNAP_index", "<i8"), ("TU_index", "<i8"), ("_entryState", "i1"),
        ("_globalIndex", "<i8"), ("can_translate", "?"),
        ("is_full_transcript", "?"), ("is_mRNA", "?"),
        ("unique_index", "<i8"), ("transcript_length", "<i8"),
    ]
    active_rnap_dtypes = [
        ("_entryState", "i1"), ("_globalIndex", "<i8"),
        ("coordinates", "<i8"), ("is_forward", "?"),
        ("domain_index", "<i4"), ("unique_index", "<i8"),
    ]
    promoter_dtypes = [
        ("TU_index", "<i8"), ("_entryState", "i1"), ("_globalIndex", "<i8"),
        ("bound_TF", "?", (4,)), ("coordinates", "<i8"),
        ("domain_index", "<i4"), ("unique_index", "<i8"),
    ]

    initial_state = {
        "environment": {"media_id": "minimal"},
        "bulk": np.array(
            [
                ("APORNAP-CPLX[c]", 1000),
                ("GUANOSINE-5DP-3DP[c]", 0),
                ("ppGpp", 0),
                ("RPOD-MONOMER[c]", 5700),
                ("RPOS-MONOMER[c]", 0),
            ],
            dtype=[("id", "U40"), ("count", int)],
        ),
        "listeners": {"mass": {"cell_mass": 1000, "dry_mass": 350}},
    }
    unique_state = {
        "full_chromosome": MetadataArray(
            np.array([(1, 0, 0, 0, False, 0) + (0,) * 9],
                     dtype=chromosome_dtypes + submass_dtypes), 1,
        ),
        "promoter": MetadataArray(
            np.array(
                [(i, 1, i, [False] * 4, subdata["replication_coordinate"], 0, i) + (0,) * 9
                 for i, subdata in enumerate(rna_data)],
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

    settings = {"total_time": 100, "initial_state": initial_state, "topology": TOPOLOGY}
    data = simulate_process(process, settings)

    # Assertions (same as original)
    bulk_timeseries = np.array(data["bulk"])
    inactive_RNAP = bulk_timeseries[:, 0]
    d_inactive_RNAP = inactive_RNAP[1:] - inactive_RNAP[:-1]
    d_active_RNAP = np.array(data["listeners"]["rnap_data"]["did_initialize"][1:])
    inits_by_TU = np.stack(data["listeners"]["rnap_data"]["rna_init_event"][1:])

    assert monotonically_decreasing(inactive_RNAP)
    assert all_nonnegative(inactive_RNAP)
    assert all_nonnegative(inits_by_TU)
    assert monotonically_decreasing(d_active_RNAP)
    assert all_nonnegative(d_active_RNAP)
    assert np.sum(d_active_RNAP) == np.sum(inits_by_TU)
    np.testing.assert_array_equal(-d_inactive_RNAP, d_active_RNAP)

    rnap_inits     = inits_by_TU[:, test_config["idx_rnap"]]
    rprotein_inits = inits_by_TU[:, test_config["idx_rprotein"]]

    expected = np.array([
        test_config["rnaSynthProbRProtein"]["minimal"][0],
        test_config["rnaSynthProbRnaPolymerase"]["minimal"][0],
        1,
    ])
    expected[2] -= expected[0] + expected[1]
    expected *= np.sum(inits_by_TU)
    actual = np.array([
        np.sum(rprotein_inits),
        np.sum(rnap_inits),
        np.sum(inits_by_TU) - np.sum(rprotein_inits) - np.sum(rnap_inits),
    ])
    fixed_prob_test = chisquare(actual, f_exp=expected)
    assert fixed_prob_test.pvalue > 0.05

    RNA_dist = np.array([
        np.sum(inits_by_TU[:, test_config["idx_mRNA"]]),
        np.sum(inits_by_TU[:, test_config["idx_tRNA"]]),
        np.sum(inits_by_TU[:, test_config["idx_rRNA"]]),
    ])
    RNA_dist = RNA_dist / RNA_dist.sum()
    RNA_synth_prob_test = chisquare(
        RNA_dist,
        [v for v in test_config["rnaSynthProbFractions"]["minimal"].values()]
    )
    assert RNA_synth_prob_test.pvalue > 0.05

    if return_data:
        return test_config, data


def run_plot(config, data):
    N = len(data["time"])
    timestep = config["time_step"]
    inits_by_TU = np.stack(data["listeners"]["rnap_data"]["rna_init_event"][1:])
    synth_probs = np.array(
        data["listeners"]["rna_synth_prob"]["actual_rna_synth_prob"][1:]
    )

    plt.subplot(2, 2, 1)
    prev = np.zeros(N - 1)
    for TU in range(synth_probs.shape[1]):
        plt.bar(data["time"][1:], synth_probs[:, TU], bottom=prev, width=timestep)
        prev += synth_probs[:, TU]
    plt.xlabel("Time (s)")
    plt.ylabel("Probability of Synthesis")
    plt.title("Theoretical Synthesis Probabilities over Time")

    plt.subplot(2, 2, 2)
    probs = np.sum(inits_by_TU, axis=0) / np.sum(inits_by_TU)
    prev = 0
    for i in range(len(probs)):
        prob = probs[i]
        plt.bar([0], [prob], bottom=prev, width=1)
        plt.text(i / len(probs) - 0.5, prev + prob / 2, config["rna_data"][i][0])
        prev += prob
    plt.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    plt.ylabel("Probability")
    plt.title("Actual Probability of Synthesis by TU")

    plt.subplot(2, 2, 3)
    prev = np.zeros(N - 1)
    for TU in range(inits_by_TU.shape[1]):
        plt.bar(data["time"][1:], inits_by_TU[:, TU], bottom=prev, width=timestep)
        prev += inits_by_TU[:, TU]
    plt.xlabel("Time (s)")
    plt.ylabel("Transcripts")
    plt.title("Transcripts over time, for all TUs")

    plt.subplot(2, 2, 4)
    grouped_inits = np.concatenate([
        [np.sum(inits_by_TU[:, config["idx_tRNA"]], axis=1)],
        [np.sum(inits_by_TU[:, config["idx_mRNA"]], axis=1)],
        [np.sum(inits_by_TU[:, config["idx_rRNA"]], axis=1)],
    ]).T
    prev = np.zeros(N - 1)
    for TU in range(grouped_inits.shape[1]):
        plt.bar(data["time"][1:], grouped_inits[:, TU], bottom=prev, width=timestep)
        prev += grouped_inits[:, TU]
    plt.xlabel("Time (s)")
    plt.ylabel("Transcripts")
    plt.title("Transcripts over time by RNA type")
    plt.legend(["tRNA", "mRNA", "rRNA"],
               bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0.0)

    plt.subplots_adjust(hspace=0.5, wspace=0.25)
    plt.gcf().set_size_inches(10, 6)
    plt.savefig("out/migration/transcript_initiation_sigma_toy.png")


def main():
    config, data = test_transcript_initiation_sigma(return_data=True)
    run_plot(config, data)


if __name__ == "__main__":
    main()
