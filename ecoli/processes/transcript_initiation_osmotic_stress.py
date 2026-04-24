"""
=================================================
Transcript Initiation under Osmotic Stress
=================================================

Extends the base TranscriptInitiation process to model how osmotic stress
reshapes RNA polymerase initiation probabilities in *E. coli*.

Biological background
---------------------
When cells experience a hyperosmotic upshift (e.g. addition of NaCl or
sorbitol), several well-characterised transcriptional responses occur:

1. **Sigma-38 (RpoS) induction** – osmotic stress stabilises RpoS and
   increases its cellular concentration, shifting the sigma-factor
   competition toward RpoS-dependent promoters (osmY, osmB, osmC, …).

2. **ppGpp accumulation** – the stringent response is co-activated,
   further suppressing rRNA/tRNA synthesis and boosting stress-gene
   expression.

3. **Reduced RNAP elongation rate** – cytoplasmic crowding and reduced
   water activity slow RNAP translocation.

4. **Osmotic-stress gene upregulation** – a subset of mRNA TUs receive a
   multiplicative boost to their basal initiation probability.

This process implements all four effects as configurable parameters so
that the magnitude of each perturbation can be swept independently.

Implementation
--------------
The class subclasses ``TranscriptInitiation`` and overrides
``calculate_request`` to:

  a. Call the parent implementation to obtain the standard
     ``promoter_init_probs`` and ``elongation_rates``.
  b. Apply a sigma-competition correction (same Mauri & Klumpp 2014
     quasi-steady-state model used in ``TranscriptInitiationSigma``).
  c. Multiply the initiation probabilities of osmotic-stress TUs by
     ``osmotic_stress_fold_change``.
  d. Scale the elongation rate by ``elongation_rate_scale``.

A companion ``Step`` process (``OsmoticStressController``) maintains
ppGpp and RpoS at stress-level counts each timestep, analogous to
``PpGppSustainedStress``.

References
----------
- Mauri M, Klumpp S (2014) PLoS Comput Biol 10(10): e1003845.
- Hengge-Aronis R (2002) Microbiol Mol Biol Rev 66(3): 373-395.
- Muffler A et al. (1996) Genes Dev 10(10): 1143-1151.
"""

import numpy as np

from vivarium.core.process import Step

from ecoli.library.schema import numpy_schema, counts, bulk_name_to_idx
from ecoli.processes.registries import topology_registry
from ecoli.processes.transcript_initiation import TranscriptInitiation
from wholecell.utils import units


# ---------------------------------------------------------------------------
# Mauri & Klumpp (2014) helpers  (same as in new_transcript_initiation_toy.py)
# ---------------------------------------------------------------------------

def _solve_holoenzyme_single(E: float, s: float, K: float) -> float:
    """Bound holoenzyme [Es] for a single sigma factor (Eq. 3)."""
    disc = max((K + E + s) ** 2 - 4.0 * E * s, 0.0)
    return 0.5 * (K + E + s - np.sqrt(disc))


def _solve_two_sigma(E: float, s70: float, sS: float,
                     K70: float, KS: float,
                     max_iter: int = 200, tol: float = 1e-6):
    """Solve [E·RpoD] and [E·RpoS] under competition (Eq. 4-8)."""
    if E <= 0 or (s70 <= 0 and sS <= 0):
        return 0.0, 0.0
    tot = max(s70 + sS, 1e-12)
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
        return np.array([1.0, 0.0])
    return np.array([Es70 / total, EsS / total])


# ---------------------------------------------------------------------------
# Osmotic-stress transcript initiation process
# ---------------------------------------------------------------------------

NAME = "ecoli-transcript-initiation-osmotic-stress"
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


class TranscriptInitiationOsmoticStress(TranscriptInitiation):
    """Transcript Initiation with osmotic-stress modulation.

    Inherits all behaviour from ``TranscriptInitiation`` and adds:

    - Sigma-factor competition (RpoD vs RpoS) via Mauri & Klumpp 2014.
    - Fold-change boost for osmotic-stress-responsive TUs.
    - Optional elongation-rate scaling to model cytoplasmic crowding.

    **Additional defaults:**

    - **rpod_id** (``str``): Bulk molecule ID for sigma-70 (RpoD).
    - **rpos_id** (``str``): Bulk molecule ID for sigma-38 (RpoS).
    - **K_E70_nM** (``float``): RpoD–core RNAP dissociation constant (nM).
    - **K_ES_nM** (``float``): RpoS–core RNAP dissociation constant (nM).
    - **osmotic_stress_tu_indices** (``np.ndarray[int]``): Indices of TUs
      that are upregulated under osmotic stress (e.g. osmY, osmB, osmC).
    - **osmotic_stress_fold_change** (``float``): Multiplicative boost
      applied to the initiation probabilities of stress TUs.
    - **elongation_rate_scale** (``float``): Factor applied to the RNAP
      elongation rate (< 1 slows elongation under crowding).
    """

    name = NAME
    topology = TOPOLOGY

    # Merge parent defaults then add osmotic-stress-specific ones
    defaults = dict(
        TranscriptInitiation.defaults,
        # sigma competition
        rpod_id="RPOD-MONOMER[c]",
        rpos_id="RPOS-MONOMER[c]",
        K_E70_nM=1.0,    # nM  (Mauri & Klumpp 2014, Table 1)
        K_ES_nM=20.0,    # nM  (stringent/stress conditions, Fig. 6)
        # osmotic stress gene upregulation
        osmotic_stress_tu_indices=np.array([], dtype=int),
        osmotic_stress_fold_change=3.0,
        # elongation rate scaling (1.0 = no change)
        elongation_rate_scale=0.85,
    )

    def __init__(self, parameters=None):
        super().__init__(parameters)

        # Sigma competition parameters
        self.rpod_id = self.parameters["rpod_id"]
        self.rpos_id = self.parameters["rpos_id"]
        self.K_E70 = self.parameters["K_E70_nM"]
        self.K_ES  = self.parameters["K_ES_nM"]

        # Osmotic stress gene indices and fold-change
        self.osmotic_stress_tu_indices = np.asarray(
            self.parameters["osmotic_stress_tu_indices"], dtype=int
        )
        self.osmotic_stress_fold_change = float(
            self.parameters["osmotic_stress_fold_change"]
        )
        self.elongation_rate_scale = float(
            self.parameters["elongation_rate_scale"]
        )

        # Bulk indices resolved lazily on first update
        self._rpod_idx = None
        self._rpos_idx = None

        # nM → molecule conversion helper (resolved lazily)
        self._cell_volume_L = None

    # ------------------------------------------------------------------
    # Helper: convert nM dissociation constant to molecule count
    # ------------------------------------------------------------------
    def _nM_to_molecules(self, K_nM: float, states) -> float:
        """Convert a concentration in nM to an expected molecule count."""
        cell_mass = states["listeners"]["mass"]["cell_mass"] * units.fg
        cell_volume = cell_mass / self.cell_density          # in litres
        n_avogadro = self.n_avogadro                         # mol^-1
        # K_nM [nmol/L] * volume [L] * N_A [mol^-1] * 1e-9
        return float((K_nM * 1e-9 * units.mol / units.L) * cell_volume * n_avogadro)

    # ------------------------------------------------------------------
    # Override calculate_request to inject osmotic-stress modulation
    # ------------------------------------------------------------------
    def calculate_request(self, timestep, states):
        # 1. Run the standard transcript-initiation request calculation.
        #    This populates self.promoter_init_probs and self.elongation_rates.
        requests = super().calculate_request(timestep, states)

        # Resolve bulk indices on first call
        if self._rpod_idx is None:
            bulk_ids = states["bulk"]["id"]
            self._rpod_idx = bulk_name_to_idx(self.rpod_id, bulk_ids)
            self._rpos_idx = bulk_name_to_idx(self.rpos_id, bulk_ids)

        # Only proceed if there are active promoters
        if not hasattr(self, "promoter_init_probs") or len(self.promoter_init_probs) == 0:
            return requests

        # 2. Sigma-factor competition (Mauri & Klumpp 2014)
        #    Scale promoter_init_probs by the RpoS holoenzyme fraction for
        #    stress TUs and by the RpoD fraction for housekeeping TUs.
        try:
            E_total = float(counts(states["bulk"], self.inactive_RNAP_idx))
            s70 = float(counts(states["bulk"], self._rpod_idx))
            sS  = float(counts(states["bulk"], self._rpos_idx))
            K70 = self._nM_to_molecules(self.K_E70, states)
            KS  = self._nM_to_molecules(self.K_ES,  states)
            f_rpod, f_rpos = sigma_holoenzyme_fractions(E_total, s70, sS, K70, KS)
        except Exception:
            # Fallback: no sigma competition if molecule counts unavailable
            f_rpod, f_rpos = 1.0, 0.0

        # Build per-promoter sigma weight vector
        #   housekeeping promoters → weighted by f_rpod
        #   osmotic-stress promoters → weighted by f_rpos
        from ecoli.library.schema import attrs as _attrs
        TU_index = _attrs(states["promoters"], ["TU_index"])[0]

        sigma_weights = np.full(len(self.promoter_init_probs), f_rpod)
        if len(self.osmotic_stress_tu_indices) > 0:
            stress_mask = np.isin(TU_index, self.osmotic_stress_tu_indices)
            sigma_weights[stress_mask] = f_rpos

        self.promoter_init_probs *= sigma_weights

        # Re-normalise (guard against all-zero)
        total = self.promoter_init_probs.sum()
        if total > 0:
            self.promoter_init_probs /= total

        # 3. Osmotic-stress gene fold-change boost
        if len(self.osmotic_stress_tu_indices) > 0:
            stress_mask = np.isin(TU_index, self.osmotic_stress_tu_indices)
            self.promoter_init_probs[stress_mask] *= self.osmotic_stress_fold_change
            # Re-normalise after boost
            total = self.promoter_init_probs.sum()
            if total > 0:
                self.promoter_init_probs /= total

        # 4. Elongation-rate scaling (cytoplasmic crowding under osmotic stress)
        if hasattr(self, "elongation_rates") and self.elongation_rates is not None:
            self.elongation_rates = self.elongation_rates * self.elongation_rate_scale

        return requests


# ---------------------------------------------------------------------------
# Companion Step: OsmoticStressController
# ---------------------------------------------------------------------------

CONTROLLER_NAME = "ecoli-osmotic-stress-controller"
CONTROLLER_TOPOLOGY = {
    "bulk": ("bulk",),
    "timestep": ("timestep",),
}
topology_registry.register(CONTROLLER_NAME, CONTROLLER_TOPOLOGY)


class OsmoticStressController(Step):
    """Maintains osmotic-stress molecular signals at target levels.

    Each timestep this Step clamps:

    - ppGpp to ``ppgpp_target_count`` (models RelA/SpoT activation).
    - RpoS to ``rpos_target_count``   (models reduced ClpXP degradation
      and increased translation under osmotic stress).

    Set either target to 0 to disable clamping for that molecule.
    """

    name = CONTROLLER_NAME
    topology = CONTROLLER_TOPOLOGY

    defaults = {
        "time_step": 1.0,
        "ppgpp_id": "GUANOSINE-5DP-3DP[c]",
        "ppgpp_target_count": 150000,   # ~190 µM moderate osmotic stress
        "rpos_id": "RPOS-MONOMER[c]",
        "rpos_target_count": 1000,      # elevated RpoS under osmotic stress
    }

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.ppgpp_id      = self.parameters["ppgpp_id"]
        self.ppgpp_target  = int(self.parameters["ppgpp_target_count"])
        self.rpos_id       = self.parameters["rpos_id"]
        self.rpos_target   = int(self.parameters["rpos_target_count"])
        self._ppgpp_idx    = None
        self._rpos_idx     = None

    def ports_schema(self):
        return {
            "bulk": numpy_schema("bulk"),
            "timestep": {"_default": self.parameters["time_step"]},
        }

    def next_update(self, timestep, states):
        bulk_ids = states["bulk"]["id"]

        if self._ppgpp_idx is None:
            self._ppgpp_idx = bulk_name_to_idx(self.ppgpp_id, bulk_ids)
        if self._rpos_idx is None and self.rpos_target > 0:
            try:
                self._rpos_idx = bulk_name_to_idx(self.rpos_id, bulk_ids)
            except Exception:
                self._rpos_idx = None

        updates = []

        # Clamp ppGpp
        if self.ppgpp_target > 0:
            curr = int(counts(states["bulk"], self._ppgpp_idx))
            delta = self.ppgpp_target - curr
            if delta != 0:
                updates.append((self._ppgpp_idx, delta))

        # Clamp RpoS (only replenish, do not cap natural accumulation)
        if self.rpos_target > 0 and self._rpos_idx is not None:
            curr = int(counts(states["bulk"], self._rpos_idx))
            if curr < self.rpos_target:
                updates.append((self._rpos_idx, self.rpos_target - curr))

        return {"bulk": updates} if updates else {}
