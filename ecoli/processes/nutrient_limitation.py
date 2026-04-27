"""
=============================================================================
Nutrient Limitation Stress Process for E. coli Whole-Cell Model
=============================================================================

Models the stringent response to carbon/amino acid starvation:

1. CARBON STARVATION SENSING
   Glucose depletion → reduced glycolytic flux → amino acid pool depletion
   → uncharged tRNA accumulation → RelA activation
   Modelled as: nutrient_availability = [glucose] / (Ks + [glucose])
   where Ks = 4 µM (Monod constant for glucose, Kovárová-Kovar 1998)

2. RelA-MEDIATED ppGpp SYNTHESIS (Haseltine & Block 1973, English et al. 2011)
   Uncharged tRNA in ribosomal A-site activates RelA
   Rate = kcat_RelA × [RelA] × f_uncharged / (KD + f_uncharged)
   kcat_RelA = 5 ppGpp/RelA/s when fully activated (English et al. 2011)
   KD = 0.3 µM (average from sim_data KD_RelA values)
   f_uncharged = fraction of uncharged tRNA (0 = all charged, 1 = all uncharged)

3. SpoT-MEDIATED ppGpp HYDROLYSIS (Xiao et al. 1991, Murray & Bremer 1996)
   Rate = kcat_SpoT × [SpoT] × [ppGpp] / (Km_SpoT + [ppGpp])
   kcat_SpoT = 0.5 s⁻¹ (Xiao et al. 1991)
   Km_SpoT = 50 µM (Murray & Bremer 1996)

4. RpoS STABILISATION (Zgurskaya et al. 1997, Hengge 2009)
   ppGpp inhibits ClpXP-mediated RpoS degradation
   RpoS half-life: 2 min (exponential) → 30 min (stationary)
   Modelled as: k_deg_RpoS = k_deg_max / (1 + [ppGpp]/K_ppGpp_RpoS)
   k_deg_max = 0.006 s⁻¹ (t½ = 2 min)
   K_ppGpp_RpoS = 100 µM

5. rRNA DOWNREGULATION (Gourse et al. 1996, Paul et al. 2004)
   ppGpp directly inhibits rRNA promoters (P1, P2)
   Already handled by the existing ppGpp regulation in TranscriptInitiation
   This process only needs to produce the correct ppGpp level

6. GROWTH ARREST
   ppGpp → reduced RNAP active fraction → less transcription → less growth
   Already handled by get_rnap_active_fraction_from_ppGpp in sim_data

Parameters from literature
--------------------------
Ks_glucose:     4 µM (Kovárová-Kovar & Egli 1998 Microbiol Mol Biol Rev)
kcat_RelA:      5 s⁻¹ per RelA (English et al. 2011 PNAS)
KD_RelA:        0.3 µM (average from sim_data)
kcat_SpoT:     0.5 s⁻¹ (Xiao et al. 1991 J Biol Chem)
Km_SpoT:       50 µM (Murray & Bremer 1996 J Mol Biol)
k_deg_RpoS_max: 0.006 s⁻¹ (t½=2 min, Zgurskaya et al. 1997)
K_ppGpp_RpoS:  100 µM (estimated from Hengge 2009)
ppGpp_basal:    ~50000 molecules (~75 µM, Cashel et al. 1996)
ppGpp_starved:  ~200000 molecules (~300 µM, Traxler et al. 2008)

References
----------
English BP et al. (2011) PNAS 108:E365-E373
Haseltine WA, Block R (1973) PNAS 70:1564-1568
Xiao H et al. (1991) J Biol Chem 266:5980-5990
Murray KD, Bremer H (1996) J Mol Biol 259:41-57
Kovárová-Kovar K, Egli T (1998) Microbiol Mol Biol Rev 62:646-666
Zgurskaya HI et al. (1997) Mol Microbiol 24:643-651
Hengge R (2009) Nat Rev Microbiol 7:263-273
Cashel M et al. (1996) in Neidhardt FC (ed) E. coli and Salmonella
Traxler MF et al. (2008) Mol Microbiol 68:1128-1148
Paul BJ et al. (2004) Annu Rev Genet 38:749-770
Gourse RL et al. (1996) Mol Microbiol 19:21-28
"""

import numpy as np

from ecoli.library.schema import numpy_schema, listener_schema, counts, bulk_name_to_idx
from ecoli.processes.registries import topology_registry
from vivarium.core.process import Step
from wholecell.utils import units

# ---------------------------------------------------------------------------
NAME = "ecoli-nutrient-limitation"
TOPOLOGY = {
    "bulk":       ("bulk",),
    "bulk_total": ("bulk",),
    "listeners":  ("listeners",),
    "timestep":   ("timestep",),
}
topology_registry.register(NAME, TOPOLOGY)

# ---------------------------------------------------------------------------
_N_A = 6.022e23
_V_CELL = 1.1e-15   # L

def _count_to_uM(n, vol=_V_CELL):
    return n / (_N_A * vol) * 1e6

def _uM_to_count(uM, vol=_V_CELL):
    return uM * 1e-6 * _N_A * vol

# Bulk molecule IDs
_GLC_ID    = "GLC[c]"
_PPGPP_ID  = "GUANOSINE-5DP-3DP[c]"
_GTP_ID    = "GTP[c]"
_ATP_ID    = "ATP[c]"
_RPOS_ID   = "RPOS-MONOMER[c]"
_RELA_ID   = "RELA-MONOMER[c]"
_SPOT_ID   = "SPOT-MONOMER[c]"


class NutrientLimitation(Step):
    """Nutrient limitation stress response.

    Models the stringent response: carbon starvation → uncharged tRNA ↑
    → RelA activation → ppGpp synthesis → growth arrest + RpoS accumulation.
    """

    name = NAME
    topology = TOPOLOGY

    defaults = {
        "time_step": 1.0,

        # ── Carbon starvation sensing ─────────────────────────────────
        # Monod constant for glucose (Kovárová-Kovar & Egli 1998)
        "Ks_glucose_uM":         4.0,
        # Fraction of uncharged tRNA at full starvation
        "max_uncharged_fraction": 0.8,

        # ── RelA ppGpp synthesis (English et al. 2011 PNAS) ───────────
        # kcat = 15 ppGpp/RelA/s when fully activated
        # (English et al. 2011: ~300/min baseline, up to 900/min with feedback)
        # Positive allosteric feedback from ppGpp (Shyp et al. 2012)
        "kcat_RelA":             15.0,    # s⁻¹ per RelA molecule
        # KD for uncharged tRNA activation of RelA
        "KD_RelA_fraction":      0.1,     # fraction uncharged for half-max

        # ── SpoT ppGpp hydrolysis (Xiao et al. 1991, Murray & Bremer 1996)
        "kcat_SpoT":             0.5,     # s⁻¹ per SpoT molecule
        "Km_SpoT_uM":           50.0,    # µM ppGpp

        # ── RpoS stabilisation (Zgurskaya et al. 1997) ───────────────
        # ppGpp inhibits ClpXP → RpoS accumulates
        "k_deg_RpoS_max":       0.006,   # s⁻¹ (t½ = 2 min in exponential)
        "K_ppGpp_RpoS_uM":      100.0,   # µM ppGpp for half-inhibition of degradation
        "k_synth_RpoS":         2.0,     # molecules/s basal RpoS synthesis

        # ── Nutrient depletion mode ───────────────────────────────────
        # Set to True to simulate carbon starvation (glucose → 0)
        "carbon_starvation":     False,
        # Rate of glucose consumption (molecules/s) — only if carbon_starvation=True
        # Set to 0 to use the model's own glucose consumption
        "glucose_depletion_rate": 0.0,    # molecules/s removed externally
        # Or set a fixed nutrient availability (0-1) to override glucose sensing
        "fixed_nutrient_availability": -1.0,  # -1 = use glucose sensing

        "seed": 0,
    }

    def __init__(self, parameters=None):
        super().__init__(parameters)
        p = self.parameters

        self.Ks_glucose     = p["Ks_glucose_uM"]
        self.max_uncharged  = p["max_uncharged_fraction"]
        self.kcat_RelA      = p["kcat_RelA"]
        self.KD_RelA        = p["KD_RelA_fraction"]
        self.kcat_SpoT      = p["kcat_SpoT"]
        self.Km_SpoT        = p["Km_SpoT_uM"]
        self.k_deg_RpoS_max = p["k_deg_RpoS_max"]
        self.K_ppGpp_RpoS   = p["K_ppGpp_RpoS_uM"]
        self.k_synth_RpoS   = p["k_synth_RpoS"]
        self.carbon_starvation = p["carbon_starvation"]
        self.glc_depletion   = p["glucose_depletion_rate"]
        self.fixed_nutrient  = p["fixed_nutrient_availability"]

        self._indices_resolved = False
        self._glc_idx = None
        self._ppgpp_idx = None
        self._gtp_idx = None
        self._atp_idx = None
        self._rpos_idx = None
        self._rela_idx = None
        self._spot_idx = None

    def ports_schema(self):
        return {
            "bulk":       numpy_schema("bulk"),
            "bulk_total": numpy_schema("bulk"),
            "listeners": {
                "mass": {"cell_mass": {"_default": 0.0}},
                "nutrient_limitation": listener_schema({
                    "nutrient_availability":   1.0,
                    "uncharged_tRNA_fraction": 0.0,
                    "ppgpp_uM":               0.0,
                    "ppgpp_synthesis_rate":    0.0,
                    "ppgpp_hydrolysis_rate":   0.0,
                    "rpos_count":             0.0,
                    "rpos_deg_rate":          0.0,
                    "growth_phase":           0.0,   # 0=exponential, 1=stationary
                }),
            },
            "timestep": {"_default": self.parameters["time_step"]},
        }

    def _resolve_indices(self, bulk):
        """Resolve bulk indices — handles both structured and plain arrays."""
        if hasattr(bulk, "dtype") and bulk.dtype.names and "id" in bulk.dtype.names:
            self._glc_idx   = bulk_name_to_idx(_GLC_ID,   bulk["id"])
            self._ppgpp_idx = bulk_name_to_idx(_PPGPP_ID, bulk["id"])
            self._gtp_idx   = bulk_name_to_idx(_GTP_ID,   bulk["id"])
            self._atp_idx   = bulk_name_to_idx(_ATP_ID,   bulk["id"])
            self._rpos_idx  = bulk_name_to_idx(_RPOS_ID,  bulk["id"])
            self._rela_idx  = bulk_name_to_idx(_RELA_ID,  bulk["id"])
            self._spot_idx  = bulk_name_to_idx(_SPOT_ID,  bulk["id"])
        else:
            # Hardcoded indices (verified from sim_data)
            self._glc_idx   = 9814    # GLC[c]
            self._ppgpp_idx = 10012   # GUANOSINE-5DP-3DP[c]
            self._gtp_idx   = 10000   # GTP[c]
            self._atp_idx   = 796     # ATP[c]
            self._rpos_idx  = 12008   # RPOS-MONOMER[c]
            self._rela_idx  = 11876   # RELA-MONOMER[c]
            self._spot_idx  = 12206   # SPOT-MONOMER[c]
        self._indices_resolved = True

    def _get(self, bulk, idx):
        if idx is None: return 0.0
        try: return float(bulk[idx])
        except: return 0.0

    def _cell_volume(self, states):
        try:
            cell_mass_fg = float(states["listeners"]["mass"]["cell_mass"])
            if cell_mass_fg > 0:
                return cell_mass_fg * 1e-15 / 1100.0  # g / (g/L) = L
        except: pass
        return _V_CELL

    def next_update(self, timestep, states):
        if not self._indices_resolved:
            self._resolve_indices(states["bulk_total"])

        bt  = states["bulk_total"]
        vol = self._cell_volume(states)

        # ── Read molecule counts ──────────────────────────────────────
        glc_count   = self._get(bt, self._glc_idx)
        ppgpp_count = self._get(bt, self._ppgpp_idx)
        gtp_count   = self._get(bt, self._gtp_idx)
        atp_count   = self._get(bt, self._atp_idx)
        rpos_count  = self._get(bt, self._rpos_idx)
        rela_count  = self._get(bt, self._rela_idx)
        spot_count  = self._get(bt, self._spot_idx)

        ppgpp_uM = _count_to_uM(ppgpp_count, vol)
        glc_uM   = _count_to_uM(glc_count, vol)

        # ── 1. Nutrient availability (Monod kinetics) ─────────────────
        if self.fixed_nutrient >= 0:
            nutrient_avail = self.fixed_nutrient
        else:
            nutrient_avail = glc_uM / (self.Ks_glucose + glc_uM) if glc_uM > 0 else 0.0

        # ── 2. Uncharged tRNA fraction ────────────────────────────────
        # Inversely proportional to nutrient availability
        # Full nutrients → f_uncharged ≈ 0.02 (normal)
        # Starvation → f_uncharged ≈ 0.8 (most tRNA uncharged)
        f_uncharged = self.max_uncharged * (1.0 - nutrient_avail)
        f_uncharged = float(np.clip(f_uncharged, 0.0, 1.0))

        # ── 3. RelA-mediated ppGpp synthesis ──────────────────────────
        # Rate = kcat_RelA × [RelA] × f_uncharged / (KD + f_uncharged)
        # With positive allosteric feedback: ppGpp increases RelA activity
        # (Shyp et al. 2012 EMBO Rep: ppGpp increases RelA kcat ~10-fold)
        # kcat_eff = kcat_RelA × (1 + [ppGpp]/K_feedback)
        K_feedback_uM = 50.0  # µM ppGpp for 2× activation
        kcat_eff = self.kcat_RelA * (1.0 + ppgpp_uM / K_feedback_uM)
        
        if rela_count > 0 and f_uncharged > 0:
            relA_rate = (kcat_eff * rela_count
                         * f_uncharged / (self.KD_RelA + f_uncharged))
        else:
            relA_rate = 0.0

        ppgpp_synthesised = int(round(relA_rate * timestep))
        # Can't synthesise more than available GTP + ATP
        ppgpp_synthesised = min(ppgpp_synthesised, int(gtp_count), int(atp_count))

        # ── 4. SpoT-mediated ppGpp hydrolysis ─────────────────────────
        # Rate = kcat_SpoT × [SpoT] × [ppGpp] / (Km + [ppGpp])
        if spot_count > 0 and ppgpp_uM > 0:
            spot_rate = (self.kcat_SpoT * spot_count
                         * ppgpp_uM / (self.Km_SpoT + ppgpp_uM))
        else:
            spot_rate = 0.0

        ppgpp_hydrolysed = int(round(spot_rate * timestep))
        ppgpp_hydrolysed = min(ppgpp_hydrolysed, int(ppgpp_count) + ppgpp_synthesised)

        # ── 5. Net ppGpp change ───────────────────────────────────────
        delta_ppgpp = ppgpp_synthesised - ppgpp_hydrolysed

        # ── 6. RpoS stabilisation ────────────────────────────────────
        # ppGpp inhibits ClpXP → RpoS degradation rate decreases
        new_ppgpp_uM = _count_to_uM(ppgpp_count + delta_ppgpp, vol)
        k_deg_RpoS = self.k_deg_RpoS_max / (1.0 + new_ppgpp_uM / self.K_ppGpp_RpoS)
        rpos_degraded = int(round(k_deg_RpoS * rpos_count * timestep))
        rpos_degraded = min(rpos_degraded, int(rpos_count))
        rpos_synthesised = int(round(self.k_synth_RpoS * timestep))
        delta_rpos = rpos_synthesised - rpos_degraded

        # ── 7. Glucose depletion (if configured) ──────────────────────
        delta_glc = 0
        if self.carbon_starvation and self.glc_depletion > 0:
            delta_glc = -min(int(round(self.glc_depletion * timestep)), int(glc_count))

        # ── 8. Growth phase indicator ─────────────────────────────────
        # 0 = exponential (ppGpp < 100 µM), 1 = stationary (ppGpp > 300 µM)
        phase = float(np.clip((new_ppgpp_uM - 100.0) / 200.0, 0.0, 1.0))

        # ── Build update ──────────────────────────────────────────────
        bulk_updates = []
        if delta_ppgpp != 0:
            bulk_updates.append((self._ppgpp_idx, delta_ppgpp))
        if ppgpp_synthesised > 0:
            bulk_updates.append((self._gtp_idx, -ppgpp_synthesised))
            bulk_updates.append((self._atp_idx, -ppgpp_synthesised))
        if ppgpp_hydrolysed > 0:
            bulk_updates.append((self._gtp_idx, ppgpp_hydrolysed))
        if delta_rpos != 0:
            bulk_updates.append((self._rpos_idx, delta_rpos))
        if delta_glc != 0:
            bulk_updates.append((self._glc_idx, delta_glc))

        return {
            "bulk": bulk_updates,
            "listeners": {
                "nutrient_limitation": {
                    "nutrient_availability":   float(nutrient_avail),
                    "uncharged_tRNA_fraction": float(f_uncharged),
                    "ppgpp_uM":               float(new_ppgpp_uM),
                    "ppgpp_synthesis_rate":    float(relA_rate),
                    "ppgpp_hydrolysis_rate":   float(spot_rate),
                    "rpos_count":             float(rpos_count + delta_rpos),
                    "rpos_deg_rate":          float(k_deg_RpoS),
                    "growth_phase":           float(phase),
                },
            },
        }
