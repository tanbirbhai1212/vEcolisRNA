"""
==============================================
Sigma Factor Competition: RpoD vs RpoS
==============================================

Implements the Mauri & Klumpp (2014) quasi-steady-state model of sigma
factor competition, integrated into the vEcoli TranscriptInitiation
PartitionedProcess.

Reference
---------
Mauri M, Klumpp S (2014) A Model for Sigma Factor Competition in Bacterial
Cells. PLoS Comput Biol 10(10): e1003845.

Biological mechanisms modeled
------------------------------
1. Quasi-steady-state holoenzyme partitioning (Eq. 3, 7-8 of the paper)
   Free core RNAP (E_free) is shared between RpoD (sigma-70) and RpoS
   (sigma-38) according to their dissociation constants K_E70 and K_ES.
   The holoenzyme concentrations are solved analytically from:

       [E_free][sigma_free] / [E*sigma] = K_E_sigma          (Eq. 7/8)
       [E] = [E_free] + [E*RpoD] + [E*RpoS]                  (Eq. 4)

   For two competing sigma factors this yields a closed-form solution
   (Eq. 10 of the paper, solved iteratively here for numerical stability).

2. ppGpp modulation of sigma-core affinity (Jishage et al. 2002)
   ppGpp weakens RpoD-core binding (increases K_E70_eff) and has little
   or no effect on RpoS-core binding, shifting competition toward RpoS
   under stress.  Implemented as:
       K_E70_eff = K_E70 * exp(+alpha_ppgpp * [ppGpp])

3. Crl activation of RpoS (Bougdour et al. 2004)
   Crl stabilises the RpoS-core complex, effectively lowering K_ES:
       K_ES_eff = K_ES / (1 + [Crl] / K_crl)

4. Per-promoter sigma preferences
   Each TU carries a weight vector [w_RpoD, w_RpoS] encoding its
   intrinsic sigma preference.  The final initiation probability is
   scaled by the dot product of this vector with the normalised
   holoenzyme fraction vector [f_RpoD, f_RpoS].

Design notes
------------
- Inherits directly from TranscriptInitiation so all existing logic
  (ppGpp regulation, tRNA attenuation, genetic perturbations, listener
  writes, evolve_state) is preserved unchanged.
- Only calculate_request() is overridden.
- Falls back to original behaviour when sigma molecule IDs are absent
  from the bulk store (safe for any sim_data that lacks them).
- Registered as "ecoli-sigma-factor-competition" so it can be swapped
  in via configs/sigma_competition.json using swap_processes.
"""

import numpy as np

from ecoli.library.schema import bulk_name_to_idx, counts, attrs
from wholecell.utils import units

from ecoli.processes.registries import topology_registry
from ecoli.processes.transcript_initiation import TranscriptInitiation

# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

NAME = "ecoli-sigma-factor-competition"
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
_RPOD_ID  = "RPOD-MONOMER[c]"   # sigma-70  (housekeeping)
_RPOS_ID  = "RPOS-MONOMER[c]"   # sigma-38  (stress / stationary phase)
_CRL_ID   = "CRL[c]"            # Crl activator of RpoS


# ---------------------------------------------------------------------------
# Core Mauri & Klumpp 2014 equilibrium solver
# ---------------------------------------------------------------------------

def _solve_holoenzyme_single(E_total: float, sigma_total: float,
                              K_Es: float) -> float:
    """Holoenzyme concentration for one sigma factor (Eq. 3 of paper).

    [Es] = 0.5 * (K_Es + [E] + [s]
                  - sqrt((K_Es + [E] + [s])^2 - 4[E][s]))
    """
    disc = (K_Es + E_total + sigma_total) ** 2 - 4.0 * E_total * sigma_total
    disc = max(disc, 0.0)
    return 0.5 * (K_Es + E_total + sigma_total - np.sqrt(disc))


def _solve_holoenzyme_two_sigma(
    E_total: float,
    s70_total: float,
    sS_total: float,
    K_E70: float,
    K_ES: float,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> tuple[float, float]:
    """Solve for [E*RpoD] and [E*RpoS] given competition (Eq. 4-8 of paper).

    Uses the iterative fixed-point scheme:
        Given [E*RpoS]_n, solve for [E*RpoD]_{n+1} treating the remaining
        core as E_eff = E_total - [E*RpoS]_n, then update [E*RpoS] similarly.

    Returns
    -------
    (Es70, EsS) : holoenzyme molecule counts (same units as inputs)
    """
    if E_total <= 0 or (s70_total <= 0 and sS_total <= 0):
        return 0.0, 0.0

    # Initial guess: proportional split
    total_sigma = s70_total + sS_total
    if total_sigma <= 0:
        return 0.0, 0.0

    Es70 = _solve_holoenzyme_single(E_total, s70_total, K_E70) * (s70_total / total_sigma)
    EsS  = _solve_holoenzyme_single(E_total, sS_total,  K_ES)  * (sS_total  / total_sigma)

    for _ in range(max_iter):
        Es70_prev, EsS_prev = Es70, EsS

        # Update Es70 given current EsS
        E_avail_70 = max(0.0, E_total - EsS)
        Es70_new = _solve_holoenzyme_single(E_avail_70, s70_total, K_E70)
        Es70_new = min(Es70_new, E_total - EsS, s70_total)

        # Update EsS given updated Es70
        E_avail_S = max(0.0, E_total - Es70_new)
        EsS_new = _solve_holoenzyme_single(E_avail_S, sS_total, K_ES)
        EsS_new = min(EsS_new, E_total - Es70_new, sS_total)

        Es70, EsS = Es70_new, EsS_new

        if abs(Es70 - Es70_prev) + abs(EsS - EsS_prev) < tol:
            break

    return max(0.0, Es70), max(0.0, EsS)


def compute_sigma_fractions(
    E_total: float,
    s70_total: float,
    sS_total: float,
    K_E70: float,
    K_ES: float,
) -> np.ndarray:
    """Return normalised holoenzyme fractions [f_RpoD, f_RpoS].

    These fractions represent the fraction of *active* RNAP that carries
    each sigma factor, used to weight per-promoter initiation probabilities.

    Parameters
    ----------
    E_total  : total core RNAP count (molecules)
    s70_total: total RpoD count (molecules)
    sS_total : total RpoS count (molecules)
    K_E70    : RpoD-core dissociation constant (same units as counts,
               i.e. molecules in a cell of volume V; convert from nM via
               K_nM * N_A * V)
    K_ES     : RpoS-core dissociation constant (same units)
    """
    Es70, EsS = _solve_holoenzyme_two_sigma(E_total, s70_total, sS_total,
                                             K_E70, K_ES)
    total_holo = Es70 + EsS
    if total_holo <= 0.0:
        # No holoenzymes formed — fall back to RpoD-only (original behaviour)
        return np.array([1.0, 0.0])
    return np.array([Es70 / total_holo, EsS / total_holo])


# ---------------------------------------------------------------------------
# Process class
# ---------------------------------------------------------------------------

class SigmaFactorCompetition(TranscriptInitiation):
    """Transcript initiation with Mauri & Klumpp (2014) sigma competition.

    Swaps in as a drop-in replacement for ecoli-transcript-initiation.
    All original logic is preserved; only the promoter initiation
    probabilities are modulated by the sigma competition layer.

    New parameters (all optional)
    ------------------------------
    rpod_id : str
        Bulk molecule ID for RpoD.  Default: "RPOD-MONOMER[c]".
    rpos_id : str
        Bulk molecule ID for RpoS.  Default: "RPOS-MONOMER[c]".
    crl_id : str
        Bulk molecule ID for Crl.   Default: "CRL[c]".

    K_E70_nM : float
        RpoD-core dissociation constant in nM.  Default: 1.0 nM
        (Mauri & Klumpp Table 1 / Table 2 fit value ~1-130 nM range;
         1 nM is the strong-binding default used in their simulations).
    K_ES_nM : float
        RpoS-core dissociation constant in nM.  Default: 20.0 nM
        (consistent with Mauri & Klumpp Table 1 KEsAlt = 20 nM used
         for the stringent response analysis, Fig. 6).

    ppgpp_K_E70_sensitivity : float
        ppGpp weakens RpoD-core binding.  Effective K_E70 is scaled as:
            K_E70_eff = K_E70 * exp(alpha * [ppGpp]_uM)
        Default alpha = 0.005 (modest effect; set to 0 to disable).

    K_crl_molecules : float
        Half-saturation constant for Crl activation of RpoS (molecules).
        Effective K_ES_eff = K_ES / (1 + [Crl] / K_crl).
        Default: 500 molecules (~0.6 uM in a 1.32 fL cell).

    promoter_sigma_weights : np.ndarray, shape (n_TUs, 2)
        Per-TU preference weights [w_RpoD, w_RpoS].  Rows normalised
        internally.  If omitted, all TUs default to [1, 0] (RpoD-only),
        matching original behaviour.
    rpos_target_tu_indices : np.ndarray[int]
        Convenience shortcut: indices of RpoS-dependent TUs.  Used to
        auto-build promoter_sigma_weights when the full matrix is absent.
    """

    name = NAME
    topology = TOPOLOGY

    defaults = dict(
        TranscriptInitiation.defaults,
        # molecule IDs
        rpod_id=_RPOD_ID,
        rpos_id=_RPOS_ID,
        crl_id=_CRL_ID,
        # dissociation constants (nM) — Mauri & Klumpp 2014 Table 1/2
        K_E70_nM=1.0,
        K_ES_nM=20.0,
        # ppGpp effect on RpoD affinity
        ppgpp_K_E70_sensitivity=0.005,   # per µM ppGpp
        # Crl activation of RpoS
        K_crl_molecules=500.0,
        # per-TU sigma weights
        promoter_sigma_weights=np.array([]),
        rpos_target_tu_indices=np.array([], dtype=int),
    )

    def __init__(self, parameters=None):
        super().__init__(parameters)

        self.rpod_id = self.parameters["rpod_id"]
        self.rpos_id = self.parameters["rpos_id"]
        self.crl_id  = self.parameters["crl_id"]

        # Store nM values; convert to molecule counts lazily (need cell volume)
        self._K_E70_nM = float(self.parameters["K_E70_nM"])
        self._K_ES_nM  = float(self.parameters["K_ES_nM"])
        self._ppgpp_alpha = float(self.parameters["ppgpp_K_E70_sensitivity"])
        self._K_crl   = float(self.parameters["K_crl_molecules"])

        self.rpos_target_tu_indices = np.asarray(
            self.parameters["rpos_target_tu_indices"], dtype=int
        )

        raw_weights = np.asarray(
            self.parameters["promoter_sigma_weights"], dtype=np.float64
        )
        self._sigma_weights = self._build_sigma_weights(raw_weights)

        # Bulk indices — resolved lazily on first timestep
        self._rpod_idx = None
        self._rpos_idx = None
        self._crl_idx  = None

        # Diagnostics
        self.last_sigma_fractions = np.array([1.0, 0.0])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_sigma_weights(self, raw: np.ndarray) -> np.ndarray:
        """Return a row-normalised (n_TUs, 2) weight matrix."""
        if raw.size > 0:
            assert raw.shape == (self.n_TUs, 2), (
                f"promoter_sigma_weights must be ({self.n_TUs}, 2), got {raw.shape}"
            )
            w = raw.copy()
        else:
            w = np.zeros((self.n_TUs, 2), dtype=np.float64)
            w[:, 0] = 1.0   # all TUs default to RpoD
            if self.rpos_target_tu_indices.size > 0:
                valid = self.rpos_target_tu_indices[
                    self.rpos_target_tu_indices < self.n_TUs
                ]
                w[valid, 0] = 0.0
                w[valid, 1] = 1.0
        row_sums = w.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return w / row_sums

    def _resolve_bulk_indices(self, states) -> None:
        bulk_ids = states["bulk"]["id"]
        def _safe(mol_id):
            try:
                return bulk_name_to_idx(mol_id, bulk_ids)
            except Exception:
                return None
        self._rpod_idx = _safe(self.rpod_id)
        self._rpos_idx = _safe(self.rpos_id)
        self._crl_idx  = _safe(self.crl_id)

    def _nM_to_molecules(self, K_nM: float, states) -> float:
        """Convert a dissociation constant from nM to molecule counts.

        Uses cell volume from the mass listener so units are consistent
        with the bulk molecule counts.
        """
        cell_mass   = states["listeners"]["mass"]["cell_mass"] * units.fg
        cell_volume = cell_mass / self.cell_density          # L
        # 1 nM = 1e-9 mol/L  →  molecules = 1e-9 * N_A * V
        return float(
            (1e-9 * units.mol / units.L * self.n_avogadro * cell_volume)
            .asNumber()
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
        return conc_M * 1e6   # convert to µM

    def _effective_Kd(self, states) -> tuple[float, float]:
        """Return effective K_E70 and K_ES in molecule units.

        Applies ppGpp weakening of RpoD affinity (Jishage et al. 2002)
        and Crl strengthening of RpoS affinity (Bougdour et al. 2004).
        """
        K_E70_mol = self._nM_to_molecules(self._K_E70_nM, states)
        K_ES_mol  = self._nM_to_molecules(self._K_ES_nM,  states)

        # ppGpp weakens RpoD-core binding
        ppgpp_uM = self._get_ppgpp_uM(states)
        K_E70_eff = K_E70_mol * np.exp(self._ppgpp_alpha * ppgpp_uM)

        # Crl strengthens RpoS-core binding
        if self._crl_idx is not None:
            crl_count = float(counts(states["bulk"], self._crl_idx))
            K_ES_eff = K_ES_mol / (1.0 + crl_count / self._K_crl)
        else:
            K_ES_eff = K_ES_mol

        return K_E70_eff, K_ES_eff

    def _sigma_modulation(self, TU_index: np.ndarray, states) -> np.ndarray:
        """Per-promoter sigma modulation factors (Mauri & Klumpp Eq. 3-8).

        Returns array of length n_promoters where each value is the
        dot product of the promoter's sigma weight with the holoenzyme
        fraction vector [f_RpoD, f_RpoS].
        """
        # Molecule counts
        E_total  = float(counts(states["bulk"], self.inactive_RNAP_idx))
        s70_total = (float(counts(states["bulk"], self._rpod_idx))
                     if self._rpod_idx is not None else 5700.0)
        sS_total  = (float(counts(states["bulk"], self._rpos_idx))
                     if self._rpos_idx is not None else 0.0)

        K_E70_eff, K_ES_eff = self._effective_Kd(states)

        fractions = compute_sigma_fractions(
            E_total, s70_total, sS_total, K_E70_eff, K_ES_eff
        )
        self.last_sigma_fractions = fractions

        weights = self._sigma_weights[TU_index, :]   # (n_promoters, 2)
        return weights.dot(fractions)                 # (n_promoters,)

    # ------------------------------------------------------------------
    # Override: calculate_request
    # ------------------------------------------------------------------

    def calculate_request(self, timestep, states):
        # First-call initialisation (parent uses ppgpp_idx as sentinel)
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

        # Scale promoter probabilities by sigma competition
        modulation = self._sigma_modulation(TU_index, states)
        self.promoter_init_probs *= modulation

        # Re-normalise
        prob_sum = self.promoter_init_probs.sum()
        if prob_sum > 0.0:
            self.promoter_init_probs /= prob_sum
        else:
            # Fallback: uniform (should never happen in practice)
            self.promoter_init_probs = (
                np.ones_like(self.promoter_init_probs)
                / len(self.promoter_init_probs)
            )

        return requests


# ---------------------------------------------------------------------------
# Standalone unit test (no sim_data needed)
# ---------------------------------------------------------------------------

def _test_mauri_klumpp():
    """Verify the equilibrium solver against Mauri & Klumpp 2014 Fig. 2A.

    Setup: E=11400, s70=5700, K_E70=K_ES=1 nM (equal affinities).
    When sAlt << s70, Es70 ≈ 5700 and EsAlt ≈ sAlt (no competition).
    When sAlt >> s70, competition sets in and Es70 is reduced.
    """
    # Convert 1 nM to molecule counts in a 1.32 fL cell
    N_A = 6.022e23
    V   = 1.32e-15   # L
    K_mol = 1e-9 * N_A * V   # ≈ 0.795 molecules  (very strong binding)

    E = 11400.0
    s70 = 5700.0

    # Low sAlt: no competition expected
    Es70_low, EsS_low = _solve_holoenzyme_two_sigma(E, s70, 100.0, K_mol, K_mol)
    assert Es70_low > 5600, f"Expected ~5700 Es70, got {Es70_low:.1f}"
    assert EsS_low < 110,   f"Expected ~100 EsS, got {EsS_low:.1f}"

    # High sAlt: competition — Es70 should drop
    Es70_high, EsS_high = _solve_holoenzyme_two_sigma(E, s70, 10000.0, K_mol, K_mol)
    assert Es70_high < Es70_low, "Es70 should decrease when sAlt is high"

    # Equal amounts, equal affinities → equal holoenzymes
    Es70_eq, EsS_eq = _solve_holoenzyme_two_sigma(E, 5000.0, 5000.0, K_mol, K_mol)
    assert abs(Es70_eq - EsS_eq) < 10, (
        f"Equal sigma should give equal holoenzymes, got {Es70_eq:.1f} vs {EsS_eq:.1f}"
    )

    # ppGpp effect: weaker RpoD affinity → more RpoS holoenzyme
    K_E70_weak = K_mol * 10   # 10x weaker (ppGpp effect)
    f_exp  = compute_sigma_fractions(E, s70, 1000.0, K_mol,      K_mol)
    f_ppgpp = compute_sigma_fractions(E, s70, 1000.0, K_E70_weak, K_mol)
    assert f_ppgpp[1] > f_exp[1], "ppGpp should increase RpoS fraction"

    print(f"Low sAlt:   Es70={Es70_low:.0f}  EsS={EsS_low:.0f}")
    print(f"High sAlt:  Es70={Es70_high:.0f}  EsS={EsS_high:.0f}")
    print(f"Equal sigma fractions: RpoD={f_exp[0]:.3f}  RpoS={f_exp[1]:.3f}")
    print(f"With ppGpp: RpoD={f_ppgpp[0]:.3f}  RpoS={f_ppgpp[1]:.3f}")
    print("All Mauri & Klumpp solver tests passed.")


if __name__ == "__main__":
    _test_mauri_klumpp()
