
"""
=============================================================================
Sigma-Factor-Based Transcript Initiation
=============================================================================

A single process that replaces the original TranscriptInitiation with a
mechanistic sigma factor competition model covering both exponential and
stationary phase transcription.

Biological design
-----------------
Five sigma factors compete for the same pool of core RNAP (E):

    σ70  (RpoD)  — housekeeping, exponential phase
    σ38  (RpoS)  — stationary phase / stress
    σ32  (RpoH)  — heat shock
    σ24  (RpoE)  — envelope / oxidative stress
    σ54  (RpoN)  — nitrogen limitation

Each promoter carries a weight vector [w_σ70, w_σ38, w_σ32, w_σ24, w_σ54]
encoding its intrinsic sigma preference.  Weights are derived from:
  - ppGpp synth_prob response (exponential vs stationary phase)
  - Literature regulon sizes (RegulonDB / EcoCyc)

Competition is solved via the Mauri & Klumpp (2014) iterative fixed-point
scheme (Eq. 3-10), extended to N sigma factors.

ppGpp modulation
----------------
ppGpp weakens RpoD-core affinity (Jishage et al. 2002):
    K_E70_eff = K_E70 * exp(alpha * [ppGpp]_µM)

This automatically shifts the holoenzyme distribution from σ70 to σ38
as ppGpp accumulates during nutrient stress / stationary phase entry.

Phase behaviour
---------------
Exponential phase (ppGpp ~ 0):
    K_E70_eff ≈ K_E70 (1 nM) → σ70 dominates → rRNA/ribosomal genes high
Stationary phase (ppGpp ~ 200-500 µM):
    K_E70_eff ≈ 5-10 nM → σ38 competes effectively → stress genes high

References
----------
Mauri M, Klumpp S (2014) PLoS Comput Biol 10(10):e1003845
Jishage M et al. (2002) Genes Dev 16:1260-1270
Bougdour A et al. (2004) J Biol Chem 279:19540-19550
Gruber TM, Gross CA (2003) Annu Rev Microbiol 57:441-466
Hengge R (2009) Nat Rev Microbiol 7:263-273

Registration
------------
NAME = "ecoli-sigma-factor-transcript-initiation"
Swap in via configs/sigma_factor_wcm.json:
    "swap_processes": {
        "ecoli-transcript-initiation":
        "ecoli-sigma-factor-transcript-initiation"
    }
"""

import numpy as np
import scipy.sparse
from typing import cast

from ecoli.library.schema import (
    bulk_name_to_idx, counts, attrs,
    numpy_schema, listener_schema, create_unique_indices,
)
from wholecell.utils import units
from ecoli.processes.registries import topology_registry
from ecoli.processes.transcript_initiation import TranscriptInitiation

# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
NAME = "ecoli-sigma-factor-transcript-initiation"
TOPOLOGY = {
    "environment":      ("environment",),
    "full_chromosomes": ("unique", "full_chromosome"),
    "RNAs":             ("unique", "RNA"),
    "active_RNAPs":     ("unique", "active_RNAP"),
    "promoters":        ("unique", "promoter"),
    "bulk":             ("bulk",),
    "listeners":        ("listeners",),
    "timestep":         ("timestep",),
}
topology_registry.register(NAME, TOPOLOGY)

# ---------------------------------------------------------------------------
# Sigma factor metadata
# ---------------------------------------------------------------------------
# (bulk_id, Kd_nM, ppGpp_sensitivity, description)
SIGMA_FACTORS = [
    ("RPOD-MONOMER[c]", 1.0,   0.005, "σ70 RpoD housekeeping"),
    ("RPOS-MONOMER[c]", 20.0,  0.0,   "σ38 RpoS stationary/stress"),
    ("RPOH-MONOMER[c]", 50.0,  0.0,   "σ32 RpoH heat shock"),
    ("RPOE-MONOMER[c]", 80.0,  0.0,   "σ24 RpoE envelope stress"),
    ("RPON-MONOMER[c]", 100.0, 0.0,   "σ54 RpoN nitrogen"),
]
N_SIGMA = len(SIGMA_FACTORS)
SIGMA_NAMES = [s[3] for s in SIGMA_FACTORS]

# ---------------------------------------------------------------------------
# Mauri & Klumpp (2014) N-sigma equilibrium solver
# ---------------------------------------------------------------------------

def _solve_holoenzyme_single(E: float, s: float, K: float) -> float:
    """[Es] for one sigma factor (Eq. 3)."""
    disc = max((K + E + s) ** 2 - 4.0 * E * s, 0.0)
    return 0.5 * (K + E + s - np.sqrt(disc))


def solve_n_sigma_competition(
    E_total: float,
    sigma_counts: np.ndarray,   # shape (N,)
    K_eff: np.ndarray,          # shape (N,) — effective Kd in molecule units
    max_iter: int = 300,
    tol: float = 1e-8,
) -> np.ndarray:
    """Solve holoenzyme counts [E·σᵢ] for N competing sigma factors.

    Extends Mauri & Klumpp (2014) Eq. 4-8 to N sigma factors via
    alternating fixed-point iteration:
        For each σᵢ: E_avail_i = E_total - Σ_{j≠i} [E·σⱼ]
                     [E·σᵢ] = solve_single(E_avail_i, σᵢ, Kᵢ)

    Parameters
    ----------
    E_total      : total core RNAP (molecules)
    sigma_counts : total count of each sigma factor (molecules)
    K_eff        : effective dissociation constants (molecule units)

    Returns
    -------
    Es : holoenzyme counts, shape (N,)
    """
    N = len(sigma_counts)
    if E_total <= 0.0 or sigma_counts.sum() <= 0.0:
        return np.zeros(N)

    # Initial guess: proportional split
    tot_sigma = sigma_counts.sum()
    Es = np.array([
        _solve_holoenzyme_single(E_total, sigma_counts[i], K_eff[i])
        * sigma_counts[i] / tot_sigma
        for i in range(N)
    ])
    Es = np.maximum(Es, 0.0)

    for _ in range(max_iter):
        Es_prev = Es.copy()
        for i in range(N):
            E_avail = max(0.0, E_total - Es.sum() + Es[i])
            Es_new  = _solve_holoenzyme_single(E_avail, sigma_counts[i], K_eff[i])
            Es[i]   = min(max(0.0, Es_new), E_avail, sigma_counts[i])
        if np.abs(Es - Es_prev).sum() < tol:
            break

    return np.maximum(Es, 0.0)


def holoenzyme_fractions(
    E_total: float,
    sigma_counts: np.ndarray,
    K_eff: np.ndarray,
) -> np.ndarray:
    """Return normalised holoenzyme fractions [f_σ70, f_σ38, ...], shape (N,)."""
    Es = solve_n_sigma_competition(E_total, sigma_counts, K_eff)
    total = Es.sum()
    if total <= 0.0:
        f = np.zeros(N_SIGMA)
        f[0] = 1.0   # fallback: all σ70
        return f
    return Es / total


# ---------------------------------------------------------------------------
# Process class
# ---------------------------------------------------------------------------

class SigmaFactorTranscriptInitiation(TranscriptInitiation):
    """Transcript initiation with full N-sigma factor competition.

    Inherits all original TranscriptInitiation logic and extends it with:
    - Per-promoter sigma preference weights (n_TUs × N_sigma)
    - N-sigma Mauri & Klumpp equilibrium solver
    - ppGpp modulation of σ70 affinity
    - Extended listener outputs for all sigma fractions

    Exponential phase: low ppGpp → σ70 dominates → rRNA/ribosomal genes high
    Stationary phase:  high ppGpp → σ38 rises → stress genes upregulated
    """

    name = NAME
    topology = TOPOLOGY

    defaults = dict(
        TranscriptInitiation.defaults,
        # Sigma factor bulk IDs
        sigma_ids=[s[0] for s in SIGMA_FACTORS],
        # Dissociation constants (nM) — Mauri & Klumpp 2014 / literature
        sigma_Kd_nM=np.array([s[1] for s in SIGMA_FACTORS]),
        # ppGpp sensitivity per sigma (only σ70 is sensitive)
        sigma_ppgpp_sensitivity=np.array([s[2] for s in SIGMA_FACTORS]),
        # Sequestration fractions (fraction of each sigma that is free)
        # Calibrated to reproduce Grigorova et al. 2006: f_σ70≈0.85 in exponential
        # σ70: 1.0 (no sequestration)
        # σ38: 0.02 (98% degraded by ClpXP in exponential, Zgurskaya et al. 1997)
        # σ32: 0.01 (99% sequestered by DnaK/DnaJ/GrpE, Guisbert et al. 2004)
        # σ24: 0.05 (95% sequestered by RseA, Ades et al. 1999)
        # σ54: 0.02 (requires EBP activator, Cannon et al. 1999)
        sigma_free_fractions=np.array([1.0, 0.02, 0.01, 0.05, 0.02]),
        # Per-TU sigma weights (n_TUs × N_sigma) — built by sim_data
        promoter_sigma_weights=np.array([]),
    )

    def __init__(self, parameters=None):
        super().__init__(parameters)

        self._sigma_ids  = list(self.parameters["sigma_ids"])
        self._Kd_nM      = np.asarray(self.parameters["sigma_Kd_nM"],   dtype=float)
        self._ppgpp_sens = np.asarray(self.parameters["sigma_ppgpp_sensitivity"], dtype=float)
        self._free_fracs = np.asarray(
            self.parameters.get("sigma_free_fractions",
                                 np.array([1.0, 0.02, 0.01, 0.05, 0.02])),
            dtype=float,
        )

        raw_w = np.asarray(self.parameters["promoter_sigma_weights"], dtype=float)
        self._sigma_weights = self._build_weights(raw_w)

        # Bulk indices — resolved lazily
        self._sigma_idx = None   # shape (N_sigma,) or list of int/None

        # Diagnostics
        self.last_fractions = np.zeros(N_SIGMA)
        self.last_fractions[0] = 1.0
        self.last_Es = np.zeros(N_SIGMA)
        self._last_ppgpp_uM = 0.0

    # ------------------------------------------------------------------
    # Override ports_schema to add sigma listener
    # ------------------------------------------------------------------

    def ports_schema(self):
        schema = super().ports_schema()
        schema["listeners"]["sigma_factors"] = listener_schema({
            "f_sigma70":  0.0,
            "f_sigma38":  0.0,
            "f_sigma32":  0.0,
            "f_sigma24":  0.0,
            "f_sigma54":  0.0,
            "Es70_count": 0.0,
            "EsS_count":  0.0,
            "ppgpp_uM":   0.0,
            "K_E70_eff_nM": 0.0,
            "phase":      0.0,   # 0=exponential, 1=stationary
        })
        return schema

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_weights(self, raw: np.ndarray) -> np.ndarray:
        """Return row-normalised (n_TUs, N_sigma) weight matrix."""
        if raw.size > 0 and raw.ndim == 2 and raw.shape[1] == N_SIGMA:
            w = raw.copy()
        else:
            # Fallback: all σ70
            w = np.zeros((self.n_TUs, N_SIGMA))
            w[:, 0] = 1.0
        row_sums = w.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0.0] = 1.0
        return w / row_sums

    def _resolve_sigma_indices(self, states) -> None:
        bulk_ids = states["bulk"]["id"]
        self._sigma_idx = []
        for sid in self._sigma_ids:
            try:
                self._sigma_idx.append(bulk_name_to_idx(sid, bulk_ids))
            except Exception:
                self._sigma_idx.append(None)

    def _nM_to_mol(self, K_nM: float, states) -> float:
        cell_mass   = states["listeners"]["mass"]["cell_mass"] * units.fg
        cell_volume = cell_mass / self.cell_density
        return float(
            (1e-9 * units.mol / units.L * self.n_avogadro * cell_volume).asNumber()
        ) * K_nM

    def _get_ppgpp_uM(self, states) -> float:
        if self.ppgpp_idx is None:
            return 0.0
        cell_mass   = states["listeners"]["mass"]["cell_mass"] * units.fg
        cell_volume = cell_mass / self.cell_density
        c2m = 1.0 / (self.n_avogadro * cell_volume)
        conc_M = float(
            (counts(states["bulk"], self.ppgpp_idx) * c2m).asNumber(units.mol / units.L)
        )
        return conc_M * 1e6

    def _apply_sigma_competition(self, TU_index: np.ndarray, states) -> None:
        """Scale promoter_init_probs by N-sigma holoenzyme fractions.

        Steps:
        1. Read sigma factor counts from bulk
        2. Compute effective Kd for each sigma (ppGpp modulates σ70)
        3. Solve Mauri & Klumpp N-sigma equilibrium
        4. Weight per-promoter probs by w · f
        5. Re-normalise
        """
        # Sigma factor counts — apply sequestration fractions to get free sigma
        sigma_counts = np.zeros(N_SIGMA)
        for i, idx in enumerate(self._sigma_idx):
            if idx is not None:
                sigma_counts[i] = float(counts(states["bulk"], idx))
            else:
                # Fallback defaults (molecules)
                sigma_counts[i] = [5700, 300, 50, 30, 100][i]
        # Only free (unsequestered) sigma competes for core RNAP
        sigma_counts = sigma_counts * self._free_fracs

        # Core RNAP
        E_total = float(counts(states["bulk"], self.inactive_RNAP_idx))

        # Effective Kd in molecule units
        ppgpp_uM = self._get_ppgpp_uM(states)
        mol_per_nM = self._nM_to_mol(1.0, states)
        K_eff = np.array([
            self._Kd_nM[i] * mol_per_nM * np.exp(self._ppgpp_sens[i] * ppgpp_uM)
            for i in range(N_SIGMA)
        ])

        # Solve competition
        fractions = holoenzyme_fractions(E_total, sigma_counts, K_eff)
        Es = solve_n_sigma_competition(E_total, sigma_counts, K_eff)

        # Per-promoter modulation: dot(weights[TU_index], fractions)
        modulation = self._sigma_weights[TU_index, :].dot(fractions)
        modulation = np.clip(modulation, 0.0, 1.0)
        self.promoter_init_probs *= modulation

        # NaN guard + renormalise
        self.promoter_init_probs = np.nan_to_num(
            self.promoter_init_probs, nan=0.0, posinf=0.0, neginf=0.0
        )
        self.promoter_init_probs = np.clip(self.promoter_init_probs, 0.0, None)
        prob_sum = self.promoter_init_probs.sum()
        if prob_sum > 0.0:
            self.promoter_init_probs /= prob_sum
        else:
            n = len(self.promoter_init_probs)
            self.promoter_init_probs = np.ones(n) / n

        # Store diagnostics
        self.last_fractions = fractions
        self.last_Es        = Es
        self._last_ppgpp_uM = ppgpp_uM
        self._last_K_E70_eff_nM = float(K_eff[0] / mol_per_nM) if mol_per_nM > 0 else 0.0

    # ------------------------------------------------------------------
    # Override calculate_request
    # ------------------------------------------------------------------

    def calculate_request(self, timestep, states):
        # First-call: resolve indices
        if self.ppgpp_idx is None:
            bulk_ids = states["bulk"]["id"]
            self.ppgpp_idx = bulk_name_to_idx(self.ppgpp, bulk_ids)
            self.inactive_RNAP_idx = bulk_name_to_idx(self.inactive_RNAP, bulk_ids)
            self._resolve_sigma_indices(states)

        requests = super().calculate_request(timestep, states)

        if states["full_chromosomes"]["_entryState"].sum() == 0:
            return requests

        TU_index = attrs(states["promoters"], ["TU_index"])[0]
        self._apply_sigma_competition(TU_index, states)
        return requests

    # ------------------------------------------------------------------
    # Override evolve_state — NaN-safe + sigma listener writes
    # ------------------------------------------------------------------

    def evolve_state(self, timestep, states):
        # Sanitize before overcrowding loop
        if hasattr(self, "promoter_init_probs") and len(self.promoter_init_probs) > 0:
            self.promoter_init_probs = np.nan_to_num(
                self.promoter_init_probs, nan=0.0, posinf=0.0, neginf=0.0
            )
            self.promoter_init_probs = np.clip(self.promoter_init_probs, 0.0, None)
            s = self.promoter_init_probs.sum()
            if s > 0.0:
                self.promoter_init_probs /= s
            else:
                n = len(self.promoter_init_probs)
                self.promoter_init_probs = np.ones(n) / n

        update = super().evolve_state(timestep, states)

        # Determine phase: 0=exponential, 1=stationary
        ppgpp_uM = getattr(self, "_last_ppgpp_uM", 0.0)
        phase = float(np.clip(ppgpp_uM / 200.0, 0.0, 1.0))

        update.setdefault("listeners", {})
        update["listeners"]["sigma_factors"] = {
            "f_sigma70":    float(self.last_fractions[0]),
            "f_sigma38":    float(self.last_fractions[1]),
            "f_sigma32":    float(self.last_fractions[2]),
            "f_sigma24":    float(self.last_fractions[3]),
            "f_sigma54":    float(self.last_fractions[4]),
            "Es70_count":   float(self.last_Es[0]),
            "EsS_count":    float(self.last_Es[1]),
            "ppgpp_uM":     ppgpp_uM,
            "K_E70_eff_nM": float(getattr(self, "_last_K_E70_eff_nM", 0.0)),
            "phase":        phase,
        }
        return update
