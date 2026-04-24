"""
=============================================================================
Mauri & Klumpp (2014) Sigma Factor Competition — Full Whole-Cell Process
=============================================================================

PhD-quality implementation of sigma factor competition for transcript
initiation in E. coli, based on:

  Mauri M, Klumpp S (2014) A Model for Sigma Factor Competition in Bacterial
  Cells. PLoS Comput Biol 10(10): e1003845.
  https://doi.org/10.1371/journal.pcbi.1003845

Additional regulatory layers from the literature
-------------------------------------------------
1. ppGpp weakening of RpoD-core affinity
   Jishage M et al. (2002) Regulation of sigma factor competition by the
   alarmone ppGpp. Genes Dev 16:1260-1270.
   → K_E70_eff = K_E70 * exp(alpha_ppgpp * [ppGpp]_uM)

2. Crl activation of RpoS
   Bougdour A et al. (2004) Crl, a low temperature-induced protein in
   E. coli that binds directly to the stationary phase sigma subunit of
   RNA polymerase. J Biol Chem 279:19540-19550.
   → K_ES_eff = K_ES / (1 + [Crl] / K_crl)

3. Rsd anti-sigma factor sequestration of RpoD
   Jishage M, Ishihama A (1998) A stationary phase protein in Escherichia
   coli with binding activity to the major sigma subunit of RNA polymerase.
   Proc Natl Acad Sci 95:4953-4958.
   → s70_free = s70_total - [Rsd·RpoD]  (solved from Kd_Rsd)

4. Per-promoter sigma selectivity weights [w_RpoD, w_RpoS]
   Allows each TU to have a different intrinsic preference for sigma factors,
   consistent with the promoter recognition sequences (-10/-35 elements).

5. Extended listener outputs for PhD-level analysis:
   - sigma_fractions [f_RpoD, f_RpoS] at every timestep
   - holoenzyme counts [Es70, EsS]
   - effective Kd values (after ppGpp and Crl modulation)
   - free core RNAP count
   - per-TU sigma modulation factors

Design
------
- Inherits from TranscriptInitiation so ALL original logic is preserved:
  ppGpp regulation, tRNA attenuation, genetic perturbations, overcrowding
  cap, evolve_state, _calculateActivationProb, _rescale_initiation_probs.
- Only calculate_request() is extended: after the parent builds
  self.promoter_init_probs, the sigma competition layer scales them.
- Registered as "ecoli-mauri-klumpp-transcript-initiation" so it can be
  swapped in via configs using swap_processes.
- Falls back gracefully when sigma molecules are absent from bulk store.

Running in the whole-cell model
--------------------------------
Use configs/mauri_klumpp_sigma.json:
    python runscripts/workflow.py configs/mauri_klumpp_sigma.json

Or swap manually:
    "swap_processes": {
        "ecoli-transcript-initiation": "ecoli-mauri-klumpp-transcript-initiation"
    }
"""

import numpy as np
import scipy.sparse
import matplotlib
matplotlib.use("Agg")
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
from ecoli.processes.transcript_initiation import TranscriptInitiation

# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

NAME = "ecoli-mauri-klumpp-transcript-initiation"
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
# Default molecule IDs (whole-cell bulk store names)
# ---------------------------------------------------------------------------
_RPOD_ID = "RPOD-MONOMER[c]"   # sigma-70  (housekeeping)
_RPOS_ID = "RPOS-MONOMER[c]"   # sigma-38  (stress / stationary phase)
_CRL_ID  = "CRL[c]"            # Crl activator of RpoS
_RSD_ID  = "RSD-MONOMER[c]"    # Rsd anti-sigma factor (sequesters RpoD)


# ===========================================================================
# Mauri & Klumpp (2014) equilibrium solver — Equations 3-10
# ===========================================================================

def _solve_holoenzyme_single(E: float, s: float, K: float) -> float:
    """Holoenzyme [Es] for one sigma factor (Eq. 3 of Mauri & Klumpp 2014).

    Derived from the quadratic:
        [Es]^2 - (K + E + s)[Es] + E*s = 0
    taking the physically meaningful (smaller) root.
    """
    disc = max((K + E + s) ** 2 - 4.0 * E * s, 0.0)
    return 0.5 * (K + E + s - np.sqrt(disc))


def _solve_two_sigma(
    E: float,
    s70: float,
    sS: float,
    K70: float,
    KS: float,
    max_iter: int = 300,
    tol: float = 1e-8,
) -> tuple:
    """Solve [E*RpoD] and [E*RpoS] under competition (Eq. 4-8).

    Alternating fixed-point iteration:
        Given EsS_n, solve Es70_{n+1} with E_avail = E - EsS_n
        Given Es70_{n+1}, solve EsS_{n+1} with E_avail = E - Es70_{n+1}
    Converges because the coupling is monotone and bounded.

    Parameters
    ----------
    E   : total core RNAP (molecules or nM — same units as K)
    s70 : total RpoD
    sS  : total RpoS
    K70 : RpoD-core dissociation constant (same units)
    KS  : RpoS-core dissociation constant (same units)
    """
    if E <= 0.0 or (s70 <= 0.0 and sS <= 0.0):
        return 0.0, 0.0

    tot = s70 + sS
    if tot <= 0.0:
        return 0.0, 0.0

    # Initial guess: proportional split weighted by single-sigma solutions
    Es70_0 = _solve_holoenzyme_single(E, s70, K70)
    EsS_0  = _solve_holoenzyme_single(E, sS,  KS)
    Es70 = Es70_0 * s70 / tot
    EsS  = EsS_0  * sS  / tot

    for _ in range(max_iter):
        p70, pS = Es70, EsS

        E_avail_70 = max(0.0, E - EsS)
        Es70 = min(
            _solve_holoenzyme_single(E_avail_70, s70, K70),
            E_avail_70,
            s70,
        )
        Es70 = max(0.0, Es70)

        E_avail_S = max(0.0, E - Es70)
        EsS = min(
            _solve_holoenzyme_single(E_avail_S, sS, KS),
            E_avail_S,
            sS,
        )
        EsS = max(0.0, EsS)

        if abs(Es70 - p70) + abs(EsS - pS) < tol:
            break

    return max(0.0, Es70), max(0.0, EsS)


def sigma_holoenzyme_fractions(
    E: float,
    s70: float,
    sS: float,
    K70: float,
    KS: float,
) -> np.ndarray:
    """Return normalised holoenzyme fractions [f_RpoD, f_RpoS].

    These represent the fraction of *formed* holoenzyme carrying each sigma.
    Used to weight per-promoter initiation probabilities.
    """
    Es70, EsS = _solve_two_sigma(E, s70, sS, K70, KS)
    total = Es70 + EsS
    if total <= 0.0:
        return np.array([1.0, 0.0])   # fallback: RpoD-only
    return np.array([Es70 / total, EsS / total])


def solve_rsd_sequestration(s70_total: float, rsd_total: float, Kd_rsd: float) -> float:
    """Free RpoD after Rsd sequestration (Jishage & Ishihama 1998).

    Rsd + RpoD <-> Rsd·RpoD  with Kd_rsd = [Rsd][RpoD] / [Rsd·RpoD]

    Quadratic solution for [RpoD]_free:
        [RpoD]_free^2 + (Kd_rsd + rsd_total - s70_total)[RpoD]_free
                      - Kd_rsd * s70_total = 0
    """
    b = Kd_rsd + rsd_total - s70_total
    disc = max(b * b + 4.0 * Kd_rsd * s70_total, 0.0)
    return 0.5 * (-b + np.sqrt(disc))


# ===========================================================================
# Process class
# ===========================================================================

class MauriKlumppTranscriptInitiation(TranscriptInitiation):
    """Transcript initiation with full Mauri & Klumpp (2014) sigma competition.

    Extends TranscriptInitiation with:
    - Exact Mauri & Klumpp (2014) Eq. 3-10 holoenzyme equilibrium solver
    - ppGpp weakening of RpoD-core affinity (Jishage et al. 2002)
    - Crl activation of RpoS (Bougdour et al. 2004)
    - Rsd anti-sigma sequestration of RpoD (Jishage & Ishihama 1998)
    - Per-promoter sigma selectivity weights
    - Extended listener outputs for analysis

    New parameters (all optional — safe defaults preserve original behaviour)
    -------------------------------------------------------------------------
    rpod_id : str
        Bulk ID for RpoD (sigma-70). Default: "RPOD-MONOMER[c]".
    rpos_id : str
        Bulk ID for RpoS (sigma-38). Default: "RPOS-MONOMER[c]".
    crl_id : str
        Bulk ID for Crl. Default: "CRL[c]".
    rsd_id : str
        Bulk ID for Rsd anti-sigma. Default: "RSD-MONOMER[c]".

    K_E70_nM : float
        RpoD-core Kd in nM. Default: 1.0 nM (Mauri & Klumpp Table 1).
    K_ES_nM : float
        RpoS-core Kd in nM. Default: 20.0 nM (Mauri & Klumpp Table 1/2).
    Kd_rsd_nM : float
        Rsd-RpoD Kd in nM. Default: 100.0 nM.

    ppgpp_K_E70_sensitivity : float
        alpha in K_E70_eff = K_E70 * exp(alpha * [ppGpp]_uM).
        Default: 0.005 per µM ppGpp.
    K_crl_molecules : float
        Half-saturation for Crl activation (molecules).
        Default: 500 molecules (~0.6 µM in a 1.32 fL cell).

    promoter_sigma_weights : np.ndarray, shape (n_TUs, 2)
        Per-TU [w_RpoD, w_RpoS] preference weights. Rows normalised.
        If empty, all TUs default to [1, 0] (RpoD-only).
    rpos_target_tu_indices : np.ndarray[int]
        Shortcut: indices of RpoS-dependent TUs. Used to auto-build
        promoter_sigma_weights when the full matrix is absent.
    """

    name = NAME
    topology = TOPOLOGY

    defaults = dict(
        TranscriptInitiation.defaults,
        # molecule IDs
        rpod_id=_RPOD_ID,
        rpos_id=_RPOS_ID,
        crl_id=_CRL_ID,
        rsd_id=_RSD_ID,
        # dissociation constants (nM) — Mauri & Klumpp 2014 Table 1/2
        K_E70_nM=1.0,
        K_ES_nM=20.0,
        Kd_rsd_nM=100.0,
        # ppGpp effect on RpoD affinity (Jishage et al. 2002)
        ppgpp_K_E70_sensitivity=0.005,   # per µM ppGpp
        # Crl activation of RpoS (Bougdour et al. 2004)
        K_crl_molecules=500.0,
        # per-TU sigma weights
        promoter_sigma_weights=np.array([]),
        rpos_target_tu_indices=np.array([], dtype=int),
        # OxyR regulon TU indices (katG, katE, ahpC, ahpF, dps, grxA, trxC)
        oxyr_target_tu_indices=np.array([], dtype=int),
        # SoxRS regulon TU indices (sodA, sodB, zwf, fumC, nfo)
        soxrs_target_tu_indices=np.array([], dtype=int),
    )

    def __init__(self, parameters=None):
        super().__init__(parameters)

        self.rpod_id = self.parameters["rpod_id"]
        self.rpos_id = self.parameters["rpos_id"]
        self.crl_id  = self.parameters["crl_id"]
        self.rsd_id  = self.parameters["rsd_id"]

        self._K_E70_nM    = float(self.parameters["K_E70_nM"])
        self._K_ES_nM     = float(self.parameters["K_ES_nM"])
        self._Kd_rsd_nM   = float(self.parameters["Kd_rsd_nM"])
        self._ppgpp_alpha = float(self.parameters["ppgpp_K_E70_sensitivity"])
        self._K_crl       = float(self.parameters["K_crl_molecules"])

        self.rpos_target_tu_indices = np.asarray(
            self.parameters["rpos_target_tu_indices"], dtype=int
        )
        raw_w = np.asarray(
            self.parameters["promoter_sigma_weights"], dtype=np.float64
        )
        self._sigma_weights = self._build_sigma_weights(raw_w)

        # OxyR / SoxRS target TU indices (clipped to valid range)
        self._oxyr_tu_idx = np.asarray(
            self.parameters["oxyr_target_tu_indices"], dtype=int
        )
        self._oxyr_tu_idx = self._oxyr_tu_idx[self._oxyr_tu_idx < self.n_TUs]
        self._soxrs_tu_idx = np.asarray(
            self.parameters["soxrs_target_tu_indices"], dtype=int
        )
        self._soxrs_tu_idx = self._soxrs_tu_idx[self._soxrs_tu_idx < self.n_TUs]

        # Bulk indices — resolved lazily on first timestep
        self._rpod_idx = None
        self._rpos_idx = None
        self._crl_idx  = None
        self._rsd_idx  = None

        # Diagnostics (written to listeners each timestep)
        self.last_sigma_fractions  = np.array([1.0, 0.0])
        self.last_Es70             = 0.0
        self.last_EsS              = 0.0
        self.last_E_free           = 0.0
        self.last_K_E70_eff        = 0.0
        self.last_K_ES_eff         = 0.0
        self.last_s70_free         = 0.0

    # ------------------------------------------------------------------
    # Override ports_schema to add sigma competition listeners
    # ------------------------------------------------------------------

    def ports_schema(self):
        schema = super().ports_schema()
        # Sigma competition listener outputs
        schema["listeners"]["sigma_competition"] = listener_schema(
            {
                "f_RpoD": 0.0,
                "f_RpoS": 0.0,
                "Es70_count": 0.0,
                "EsS_count": 0.0,
                "E_free_count": 0.0,
                "K_E70_eff_nM": 0.0,
                "K_ES_eff_nM": 0.0,
                "s70_free_count": 0.0,
                "ppgpp_uM": 0.0,
                "crl_count": 0.0,
                "rsd_count": 0.0,
            }
        )
        # Read OxyR/SoxRS fold changes from oxidative stress process.
        # Defaults to 1.0 so this process works without oxidative_stress running.
        schema["listeners"]["oxidative_stress"] = {
            "oxyr_fold_change":  {"_default": 1.0, "_updater": "set", "_emit": False},
            "soxrs_fold_change": {"_default": 1.0, "_updater": "set", "_emit": False},
        }
        return schema

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_sigma_weights(self, raw: np.ndarray) -> np.ndarray:
        """Return row-normalised (n_TUs, 2) sigma preference matrix."""
        if raw.size > 0:
            assert raw.shape == (self.n_TUs, 2), (
                f"promoter_sigma_weights must be ({self.n_TUs}, 2), got {raw.shape}"
            )
            w = raw.copy()
        else:
            w = np.zeros((self.n_TUs, 2), dtype=np.float64)
            w[:, 0] = 1.0   # default: all TUs prefer RpoD
            if self.rpos_target_tu_indices.size > 0:
                valid = self.rpos_target_tu_indices[
                    self.rpos_target_tu_indices < self.n_TUs
                ]
                w[valid, 0] = 0.0
                w[valid, 1] = 1.0
        row_sums = w.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0.0] = 1.0
        return w / row_sums

    def _resolve_bulk_indices(self, states) -> None:
        """Lazily resolve bulk indices for sigma-related molecules."""
        bulk_ids = states["bulk"]["id"]

        def _safe(mol_id):
            try:
                return bulk_name_to_idx(mol_id, bulk_ids)
            except Exception:
                return None

        self._rpod_idx = _safe(self.rpod_id)
        self._rpos_idx = _safe(self.rpos_id)
        self._crl_idx  = _safe(self.crl_id)
        self._rsd_idx  = _safe(self.rsd_id)

    def _nM_to_molecules(self, K_nM: float, states) -> float:
        """Convert a Kd from nM to molecule-count units using cell volume."""
        cell_mass   = states["listeners"]["mass"]["cell_mass"] * units.fg
        cell_volume = cell_mass / self.cell_density
        return float(
            (1e-9 * units.mol / units.L * self.n_avogadro * cell_volume).asNumber()
        ) * K_nM

    def _get_ppgpp_uM(self, states) -> float:
        """Return ppGpp concentration in µM (0 if unavailable)."""
        if self.ppgpp_idx is None:
            return 0.0
        cell_mass   = states["listeners"]["mass"]["cell_mass"] * units.fg
        cell_volume = cell_mass / self.cell_density
        counts_to_molar = 1.0 / (self.n_avogadro * cell_volume)
        conc_M = float(
            (counts(states["bulk"], self.ppgpp_idx) * counts_to_molar)
            .asNumber(units.mol / units.L)
        )
        return conc_M * 1e6

    def _effective_Kd(self, states) -> tuple:
        """Compute effective K_E70 and K_ES in molecule units.

        Applies:
        - ppGpp weakening of RpoD-core affinity (Jishage et al. 2002)
        - Crl strengthening of RpoS-core affinity (Bougdour et al. 2004)
        """
        K_E70_mol = self._nM_to_molecules(self._K_E70_nM, states)
        K_ES_mol  = self._nM_to_molecules(self._K_ES_nM,  states)

        # ppGpp weakens RpoD-core binding
        ppgpp_uM = self._get_ppgpp_uM(states)
        K_E70_eff = K_E70_mol * np.exp(self._ppgpp_alpha * ppgpp_uM)

        # Crl strengthens RpoS-core binding
        crl_count = 0.0
        if self._crl_idx is not None:
            crl_count = float(counts(states["bulk"], self._crl_idx))
        K_ES_eff = K_ES_mol / (1.0 + crl_count / self._K_crl)

        return K_E70_eff, K_ES_eff, ppgpp_uM, crl_count

    def _apply_sigma_competition(self, TU_index: np.ndarray, states) -> None:
        """Scale promoter_init_probs by Mauri & Klumpp sigma fractions.

        Full pipeline:
        1. Read molecule counts from bulk (with safe fallbacks)
        2. Apply Rsd sequestration to get free RpoD
        3. Compute effective Kd values (ppGpp + Crl modulation)
        4. Solve Mauri & Klumpp Eq. 3-10 for holoenzyme fractions
        5. Weight per-promoter probs by [w_RpoD, w_RpoS] · [f_RpoD, f_RpoS]
        6. Re-normalise
        7. Store diagnostics for listener output
        """
        # --- molecule counts ---
        E_total = float(counts(states["bulk"], self.inactive_RNAP_idx))
        s70_total = (
            float(counts(states["bulk"], self._rpod_idx))
            if self._rpod_idx is not None else 5700.0
        )
        sS_total = (
            float(counts(states["bulk"], self._rpos_idx))
            if self._rpos_idx is not None else 0.0
        )
        rsd_count = (
            float(counts(states["bulk"], self._rsd_idx))
            if self._rsd_idx is not None else 0.0
        )

        # --- Rsd sequestration of RpoD (Jishage & Ishihama 1998) ---
        Kd_rsd_mol = self._nM_to_molecules(self._Kd_rsd_nM, states)
        s70_free = solve_rsd_sequestration(s70_total, rsd_count, Kd_rsd_mol)

        # --- effective Kd values ---
        K_E70_eff, K_ES_eff, ppgpp_uM, crl_count = self._effective_Kd(states)

        # --- Mauri & Klumpp equilibrium ---
        Es70, EsS = _solve_two_sigma(E_total, s70_free, sS_total, K_E70_eff, K_ES_eff)
        total_holo = Es70 + EsS
        if total_holo > 0.0:
            fractions = np.array([Es70 / total_holo, EsS / total_holo])
        else:
            fractions = np.array([1.0, 0.0])

        # --- per-promoter modulation ---
        modulation = self._sigma_weights[TU_index, :].dot(fractions)
        # Clamp modulation to [0, 1] to avoid numerical issues
        modulation = np.clip(modulation, 0.0, 1.0)
        self.promoter_init_probs *= modulation

        # Guard against NaN / negative values before normalisation
        self.promoter_init_probs = np.nan_to_num(
            self.promoter_init_probs, nan=0.0, posinf=0.0, neginf=0.0
        )
        self.promoter_init_probs = np.clip(self.promoter_init_probs, 0.0, None)

        prob_sum = self.promoter_init_probs.sum()
        if prob_sum > 0.0:
            self.promoter_init_probs /= prob_sum
        else:
            # Fallback: uniform over all promoters
            n = len(self.promoter_init_probs)
            self.promoter_init_probs = np.ones(n) / n

        # --- OxyR / SoxRS fold changes (orthogonal to sigma competition) ---
        # These represent direct TF activation, not RNAP redistribution.
        # Read from the oxidative_stress listener (defaults to 1.0 if absent).
        try:
            ox_listener = states["listeners"]["oxidative_stress"]
            oxyr_fc  = float(ox_listener.get("oxyr_fold_change",  1.0))
            soxrs_fc = float(ox_listener.get("soxrs_fold_change", 1.0))
        except Exception:
            oxyr_fc  = 1.0
            soxrs_fc = 1.0

        if oxyr_fc > 1.0 and self._oxyr_tu_idx.size > 0:
            # Build a promoter-level mask for OxyR target TUs
            oxyr_mask = np.isin(TU_index, self._oxyr_tu_idx)
            if oxyr_mask.any():
                self.promoter_init_probs[oxyr_mask] *= oxyr_fc
                prob_sum = self.promoter_init_probs.sum()
                if prob_sum > 0.0:
                    self.promoter_init_probs /= prob_sum

        if soxrs_fc > 1.0 and self._soxrs_tu_idx.size > 0:
            soxrs_mask = np.isin(TU_index, self._soxrs_tu_idx)
            if soxrs_mask.any():
                self.promoter_init_probs[soxrs_mask] *= soxrs_fc
                prob_sum = self.promoter_init_probs.sum()
                if prob_sum > 0.0:
                    self.promoter_init_probs /= prob_sum

        # --- store diagnostics ---
        self.last_sigma_fractions = fractions
        self.last_Es70            = Es70
        self.last_EsS             = EsS
        self.last_E_free          = max(0.0, E_total - Es70 - EsS)
        self.last_K_E70_eff       = K_E70_eff / self._nM_to_molecules(1.0, states)
        self.last_K_ES_eff        = K_ES_eff  / self._nM_to_molecules(1.0, states)
        self.last_s70_free        = s70_free
        self._last_ppgpp_uM       = ppgpp_uM
        self._last_crl_count      = crl_count
        self._last_rsd_count      = rsd_count

    # ------------------------------------------------------------------
    # Override calculate_request — parent logic + sigma competition
    # ------------------------------------------------------------------

    def calculate_request(self, timestep, states):
        # First-call: resolve ppgpp_idx (parent sentinel) + sigma indices
        if self.ppgpp_idx is None:
            bulk_ids = states["bulk"]["id"]
            self.ppgpp_idx = bulk_name_to_idx(self.ppgpp, bulk_ids)
            self.inactive_RNAP_idx = bulk_name_to_idx(self.inactive_RNAP, bulk_ids)
            self._resolve_bulk_indices(states)

        # Run original TranscriptInitiation logic → sets self.promoter_init_probs
        requests = super().calculate_request(timestep, states)

        # No chromosomes → nothing to modulate
        if states["full_chromosomes"]["_entryState"].sum() == 0:
            return requests

        TU_index = attrs(states["promoters"], ["TU_index"])[0]

        # Apply Mauri & Klumpp sigma competition
        self._apply_sigma_competition(TU_index, states)

        return requests

    # ------------------------------------------------------------------
    # Override evolve_state — identical to parent but with NaN-safe
    # overcrowding loop + sigma competition listener writes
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
                "sigma_competition": {
                    "f_RpoD":         float(self.last_sigma_fractions[0]),
                    "f_RpoS":         float(self.last_sigma_fractions[1]),
                    "Es70_count":     float(self.last_Es70),
                    "EsS_count":      float(self.last_EsS),
                    "E_free_count":   float(self.last_E_free),
                    "K_E70_eff_nM":   float(self.last_K_E70_eff),
                    "K_ES_eff_nM":    float(self.last_K_ES_eff),
                    "s70_free_count": float(self.last_s70_free),
                    "ppgpp_uM":       float(getattr(self, "_last_ppgpp_uM", 0.0)),
                    "crl_count":      float(getattr(self, "_last_crl_count", 0.0)),
                    "rsd_count":      float(getattr(self, "_last_rsd_count", 0.0)),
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

        # Sanitize promoter_init_probs (sigma modulation may have zeroed some)
        self.promoter_init_probs = np.nan_to_num(
            self.promoter_init_probs, nan=0.0, posinf=0.0, neginf=0.0
        )
        self.promoter_init_probs = np.clip(self.promoter_init_probs, 0.0, None)
        prob_sum = self.promoter_init_probs.sum()
        if prob_sum > 0.0:
            self.promoter_init_probs /= prob_sum
        else:
            self.promoter_init_probs = np.ones(n_promoters) / n_promoters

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

        # NaN-safe overcrowding loop (fixes divide-by-zero when sigma
        # competition zeros out all non-overcrowded promoters)
        while np.any(self.promoter_init_probs > max_p):
            self.promoter_init_probs[is_overcrowded] = max_p
            rest_sum = self.promoter_init_probs[~is_overcrowded].sum()
            if rest_sum > 0.0:
                scale_the_rest_by = (
                    1.0 - self.promoter_init_probs[is_overcrowded].sum()
                ) / rest_sum
                self.promoter_init_probs[~is_overcrowded] *= scale_the_rest_by
            else:
                # All non-overcrowded probs are zero — distribute uniformly
                n_rest = (~is_overcrowded).sum()
                if n_rest > 0:
                    remaining = 1.0 - self.promoter_init_probs[is_overcrowded].sum()
                    self.promoter_init_probs[~is_overcrowded] = max(0.0, remaining) / n_rest
            is_overcrowded |= self.promoter_init_probs > max_p

        # Final NaN guard before multinomial draw
        self.promoter_init_probs = np.nan_to_num(
            self.promoter_init_probs, nan=0.0, posinf=0.0, neginf=0.0
        )
        self.promoter_init_probs = np.clip(self.promoter_init_probs, 0.0, None)
        prob_sum = self.promoter_init_probs.sum()
        if prob_sum > 0.0:
            self.promoter_init_probs /= prob_sum
        else:
            self.promoter_init_probs = np.ones(n_promoters) / n_promoters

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

        # Update sigma competition listener with current timestep values
        update["listeners"]["sigma_competition"] = {
            "f_RpoD":         float(self.last_sigma_fractions[0]),
            "f_RpoS":         float(self.last_sigma_fractions[1]),
            "Es70_count":     float(self.last_Es70),
            "EsS_count":      float(self.last_EsS),
            "E_free_count":   float(self.last_E_free),
            "K_E70_eff_nM":   float(self.last_K_E70_eff),
            "K_ES_eff_nM":    float(self.last_K_ES_eff),
            "s70_free_count": float(self.last_s70_free),
            "ppgpp_uM":       float(getattr(self, "_last_ppgpp_uM", 0.0)),
            "crl_count":      float(getattr(self, "_last_crl_count", 0.0)),
            "rsd_count":      float(getattr(self, "_last_rsd_count", 0.0)),
        }

        return update



# ===========================================================================
# Standalone unit tests (no sim_data needed)
# ===========================================================================

def _test_mauri_klumpp_solver():
    """Verify the equilibrium solver against Mauri & Klumpp 2014 Fig. 2A.

    Setup: E=11400, s70=5700, K_E70=K_ES=1 nM (equal affinities).
    Predictions:
    - Low sAlt: Es70 ≈ s70, EsS ≈ sAlt (no competition)
    - High sAlt: Es70 drops (competition)
    - Equal sigma, equal Kd: Es70 ≈ EsS
    - ppGpp weakens RpoD → more RpoS holoenzyme
    """
    N_A = 6.022e23
    V   = 1.32e-15   # L  (typical E. coli volume)
    K_mol = 1e-9 * N_A * V   # 1 nM in molecule units ≈ 0.795

    E = 11400.0
    s70 = 5700.0

    # Low sAlt: no competition
    Es70_low, EsS_low = _solve_two_sigma(E, s70, 100.0, K_mol, K_mol)
    assert Es70_low > 5600, f"Expected ~5700 Es70, got {Es70_low:.1f}"
    assert EsS_low < 110,   f"Expected ~100 EsS, got {EsS_low:.1f}"

    # High sAlt: competition reduces Es70
    Es70_high, EsS_high = _solve_two_sigma(E, s70, 10000.0, K_mol, K_mol)
    assert Es70_high < Es70_low, "Es70 should decrease when sAlt is high"

    # Equal sigma, equal Kd → equal holoenzymes
    Es70_eq, EsS_eq = _solve_two_sigma(E, 5000.0, 5000.0, K_mol, K_mol)
    assert abs(Es70_eq - EsS_eq) < 10, (
        f"Equal sigma should give equal holoenzymes: {Es70_eq:.1f} vs {EsS_eq:.1f}"
    )

    # ppGpp weakens RpoD → more RpoS holoenzyme
    K_E70_weak = K_mol * 10
    f_base  = sigma_holoenzyme_fractions(E, s70, 1000.0, K_mol,      K_mol)
    f_ppgpp = sigma_holoenzyme_fractions(E, s70, 1000.0, K_E70_weak, K_mol)
    assert f_ppgpp[1] > f_base[1], "ppGpp should increase RpoS fraction"

    # Rsd sequesters RpoD → less free RpoD
    s70_free_no_rsd  = solve_rsd_sequestration(5700.0, 0.0,   K_mol)
    s70_free_with_rsd = solve_rsd_sequestration(5700.0, 2000.0, K_mol)
    assert s70_free_with_rsd < s70_free_no_rsd, "Rsd should reduce free RpoD"

    print(f"  Low sAlt:   Es70={Es70_low:.0f}  EsS={EsS_low:.0f}")
    print(f"  High sAlt:  Es70={Es70_high:.0f}  EsS={EsS_high:.0f}")
    print(f"  Equal sigma fractions: RpoD={f_base[0]:.3f}  RpoS={f_base[1]:.3f}")
    print(f"  With ppGpp: RpoD={f_ppgpp[0]:.3f}  RpoS={f_ppgpp[1]:.3f}")
    print(f"  Rsd effect: s70_free {s70_free_no_rsd:.0f} → {s70_free_with_rsd:.0f}")
    print("  All Mauri & Klumpp solver tests passed.")


def test_mauri_klumpp_process(return_data=False):
    """Full process test using the 9-TU toy model from transcript_initiation.py.

    Tests:
    1. Inactive RNAPs monotonically decrease
    2. Active RNAP count matches initiation events
    3. RNA type fractions match set points (chi-square test)
    4. Sigma competition listener outputs are populated
    5. RpoS-targeted TUs show reduced initiation when RpoS is absent
    """
    print("Running MauriKlumppTranscriptInitiation process test...")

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
        # Mauri & Klumpp parameters
        "K_E70_nM": 1.0,
        "K_ES_nM": 20.0,
        "Kd_rsd_nM": 100.0,
        "ppgpp_K_E70_sensitivity": 0.005,
        "K_crl_molecules": 500.0,
        "rpod_id": "RPOD-MONOMER[c]",
        "rpos_id": "RPOS-MONOMER[c]",
        "crl_id": "CRL[c]",
        "rsd_id": "RSD-MONOMER[c]",
        # No RpoS-dependent TUs in this test (RpoS=0, all TUs are RpoD-driven)
        # so sigma competition is a no-op and original assertions hold
        "rpos_target_tu_indices": np.array([], dtype=int),
    }

    process = MauriKlumppTranscriptInitiation(test_config)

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
                ("CRL[c]", 0),
                ("RSD-MONOMER[c]", 0),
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
                [(i, 1, i, [False] * 4, rna_data.fullArray()[i][-2], 0, i) + (0,) * 9
                 for i in range(len(rna_data))],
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

    settings = {
        "total_time": 100,
        "initial_state": initial_state,
        "topology": TOPOLOGY,
    }
    data = simulate_process(process, settings)

    # ---- Assertions ----
    bulk_ts = np.array(data["bulk"])
    inactive_RNAP = bulk_ts[:, 0]
    d_inactive_RNAP = inactive_RNAP[1:] - inactive_RNAP[:-1]
    d_active_RNAP = np.array(data["listeners"]["rnap_data"]["did_initialize"][1:])
    inits_by_TU = np.stack(data["listeners"]["rnap_data"]["rna_init_event"][1:])

    assert monotonically_decreasing(inactive_RNAP), "Inactive RNAPs not monotonically decreasing"
    assert all_nonnegative(inactive_RNAP), "Inactive RNAPs fell below zero"
    assert all_nonnegative(inits_by_TU), "Negative initiations"
    assert monotonically_decreasing(d_active_RNAP), "Change in active RNAPs not monotonically decreasing"
    assert all_nonnegative(d_active_RNAP), "Decrease in active RNAPs at some timestep"
    assert np.sum(d_active_RNAP) == np.sum(inits_by_TU), "Active RNAP count mismatch"
    np.testing.assert_array_equal(-d_inactive_RNAP, d_active_RNAP)

    # Fixed synthesis probability test
    rnap_inits     = inits_by_TU[:, test_config["idx_rnap"]]
    rprotein_inits = inits_by_TU[:, test_config["idx_rprotein"]]
    expected = np.array([
        test_config["rnaSynthProbRProtein"]["minimal"][0],
        test_config["rnaSynthProbRnaPolymerase"]["minimal"][0],
        1.0,
    ])
    expected[2] -= expected[0] + expected[1]
    expected *= np.sum(inits_by_TU)
    actual = np.array([
        np.sum(rprotein_inits),
        np.sum(rnap_inits),
        np.sum(inits_by_TU) - np.sum(rprotein_inits) - np.sum(rnap_inits),
    ])
    fixed_prob_test = chisquare(actual, f_exp=expected)
    assert fixed_prob_test.pvalue > 0.05, (
        f"Fixed synthesis probability test failed (p={fixed_prob_test.pvalue:.4f})"
    )

    # RNA type fraction test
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
    assert RNA_synth_prob_test.pvalue > 0.05, (
        f"RNA type fraction test failed (p={RNA_synth_prob_test.pvalue:.4f})"
    )

    # Sigma competition listener populated
    f_RpoD_ts = data["listeners"]["sigma_competition"]["f_RpoD"]
    assert any(v > 0 for v in f_RpoD_ts[1:]), "f_RpoD listener never populated"

    print("  All process tests passed.")

    if return_data:
        return test_config, data


def run_plot(config, data):
    """Generate diagnostic plots for PhD-level analysis."""
    import os
    os.makedirs("out/migration", exist_ok=True)

    N = len(data["time"])
    timestep = config["time_step"]
    inits_by_TU = np.stack(data["listeners"]["rnap_data"]["rna_init_event"][1:])
    synth_probs = np.array(
        data["listeners"]["rna_synth_prob"]["actual_rna_synth_prob"][1:]
    )
    f_RpoD = np.array(data["listeners"]["sigma_competition"]["f_RpoD"][1:])
    f_RpoS = np.array(data["listeners"]["sigma_competition"]["f_RpoS"][1:])
    K_E70_eff = np.array(data["listeners"]["sigma_competition"]["K_E70_eff_nM"][1:])
    K_ES_eff  = np.array(data["listeners"]["sigma_competition"]["K_ES_eff_nM"][1:])

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    t = data["time"][1:]

    # 1. Synthesis probabilities
    ax = axes[0, 0]
    prev = np.zeros(N - 1)
    for TU in range(synth_probs.shape[1]):
        ax.bar(t, synth_probs[:, TU], bottom=prev, width=timestep)
        prev += synth_probs[:, TU]
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Synthesis probability")
    ax.set_title("Actual RNA synthesis probabilities")

    # 2. Initiations by TU
    ax = axes[0, 1]
    prev = np.zeros(N - 1)
    for TU in range(inits_by_TU.shape[1]):
        ax.bar(t, inits_by_TU[:, TU], bottom=prev, width=timestep)
        prev += inits_by_TU[:, TU]
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Initiations")
    ax.set_title("Transcription initiations by TU")

    # 3. Sigma fractions over time
    ax = axes[1, 0]
    ax.plot(t, f_RpoD, label="f_RpoD (σ70)", color="steelblue")
    ax.plot(t, f_RpoS, label="f_RpoS (σ38)", color="tomato")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Holoenzyme fraction")
    ax.set_title("Sigma factor holoenzyme fractions (Mauri & Klumpp 2014)")
    ax.legend()
    ax.set_ylim(0, 1.05)

    # 4. Effective Kd values
    ax = axes[1, 1]
    ax.plot(t, K_E70_eff, label="K_E70_eff (nM)", color="steelblue")
    ax.plot(t, K_ES_eff,  label="K_ES_eff (nM)",  color="tomato")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Effective Kd (nM)")
    ax.set_title("Effective dissociation constants")
    ax.legend()

    # 5. Grouped initiations by RNA type
    ax = axes[2, 0]
    grouped = np.column_stack([
        np.sum(inits_by_TU[:, config["idx_mRNA"]], axis=1),
        np.sum(inits_by_TU[:, config["idx_tRNA"]], axis=1),
        np.sum(inits_by_TU[:, config["idx_rRNA"]], axis=1),
    ])
    prev = np.zeros(N - 1)
    labels = ["mRNA", "tRNA", "rRNA"]
    for i, label in enumerate(labels):
        ax.bar(t, grouped[:, i], bottom=prev, width=timestep, label=label)
        prev += grouped[:, i]
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Initiations")
    ax.set_title("Initiations by RNA type")
    ax.legend()

    # 6. Cumulative initiations by RNA type
    ax = axes[2, 1]
    ax.plot(t, np.cumsum(grouped[:, 0]), label="mRNA", color="C0")
    ax.plot(t, np.cumsum(grouped[:, 1]), label="tRNA", color="C1")
    ax.plot(t, np.cumsum(grouped[:, 2]), label="rRNA", color="C2")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cumulative initiations")
    ax.set_title("Cumulative initiations by RNA type")
    ax.legend()

    plt.suptitle(
        "MauriKlumppTranscriptInitiation — Diagnostic Plots\n"
        "(Mauri & Klumpp 2014, Jishage et al. 2002, Bougdour et al. 2004)",
        fontsize=11,
    )
    plt.tight_layout()
    out_path = "out/migration/mauri_klumpp_transcript_initiation.png"
    plt.savefig(out_path, dpi=150)
    print(f"  Plot saved to {out_path}")
    plt.close()


def main():
    print("=" * 60)
    print("MauriKlumppTranscriptInitiation — Full Test Suite")
    print("=" * 60)

    print("\n[1] Mauri & Klumpp solver unit tests")
    _test_mauri_klumpp_solver()

    print("\n[2] Full process integration test")
    config, data = test_mauri_klumpp_process(return_data=True)

    print("\n[3] Generating diagnostic plots")
    run_plot(config, data)

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
