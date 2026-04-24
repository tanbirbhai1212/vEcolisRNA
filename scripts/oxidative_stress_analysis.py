#!/usr/bin/env python3
"""
oxidative_stress_analysis.py
=============================
Publication-quality analysis of the OxidativeStress process.
Compares baseline (endogenous H2O2 only) vs H2O2 challenge (100 µM/s).
White background, 300 dpi, Arial font.
Saved to out/oxidative_stress_figures/
"""
import os, glob, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "Arial", "font.size": 10,
    "axes.titlesize": 11, "axes.titlepad": 8,
    "axes.labelsize": 10, "axes.labelpad": 5,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "legend.frameon": False,
    "axes.linewidth": 0.8,
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
    "pdf.fonttype": 42, "lines.linewidth": 1.6,
})

C_BASE  = "#2166AC"   # blue  — baseline
C_CHAL  = "#D6604D"   # red   — challenge
C_OXYR  = "#4DAC26"   # green — OxyR
C_SOXR  = "#F4A582"   # orange — SoxRS
C_DMG   = "#762A83"   # purple — DNA damage
C_GRAY  = "#AAAAAA"

OUT_DIR = "out/oxidative_stress_figures"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
def load_run(exp_id):
    base = (f"out/{exp_id}/history/experiment_id={exp_id}"
            f"/variant=0/lineage_seed=0/generation=1/agent_id=0")
    dfs = [pd.read_parquet(f) for f in sorted(glob.glob(f"{base}/*.pq"))]
    return pd.concat(dfs).sort_values("time").reset_index(drop=True)

print("Loading data …")
df_b = load_run("ox_stress_base_v5")
df_c = load_run("ox_stress_chal_v4")
t    = df_b["time"].to_numpy(dtype=float) / 60.0   # seconds → minutes
N    = len(t)

with open("out/ox_stress_base_v5/variant_sim_data/0.cPickle","rb") as f:
    sd = pickle.load(f)
bulk_ids = sd.internal_state.bulk_molecules.bulk_data["id"]
def bidx(n): return int(np.where(bulk_ids == n)[0][0])
IDX_H2O2  = bidx("HYDROGEN-PEROXIDE[c]")
IDX_NADPH = bidx("NADPH[c]")
IDX_GSH   = bidx("GLUTATHIONE[c]")
IDX_KATG  = bidx("HYDROPEROXIDI-CPLX[c]")
IDX_KATE  = bidx("HYDROPEROXIDII-CPLX[c]")

def col(df, c):   return df[c].to_numpy(dtype=float)
def bcol(df, i):  return np.array([r[i] for r in df["bulk"]], dtype=float)
def sc(df, c):
    try:    return col(df, f"listeners__oxidative_stress__{c}")
    except: return np.zeros(N)
def safe(v, fl=1e-9): return np.maximum(np.asarray(v, dtype=float), fl)

def lbl(ax, letter):
    ax.text(-0.13, 1.06, letter, transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left")

def save(fig, name):
    for ext in ("png", "pdf"):
        p = f"{OUT_DIR}/{name}.{ext}"
        fig.savefig(p)
        print(f"  Saved: {p}")
    plt.close(fig)

# Pre-compute series
h2o2_b  = bcol(df_b, IDX_H2O2);   h2o2_c  = bcol(df_c, IDX_H2O2)
nadph_b = bcol(df_b, IDX_NADPH);  nadph_c = bcol(df_c, IDX_NADPH)
katg_b  = bcol(df_b, IDX_KATG);   katg_c  = bcol(df_c, IDX_KATG)
kate_b  = bcol(df_b, IDX_KATE);   kate_c  = bcol(df_c, IDX_KATE)

h2o2_uM_b = sc(df_b,"h2o2_uM");   h2o2_uM_c = sc(df_c,"h2o2_uM")
oxyr_b    = sc(df_b,"oxyr_ox_fraction"); oxyr_c = sc(df_c,"oxyr_ox_fraction")
soxr_b    = sc(df_b,"soxr_ox_fraction"); soxr_c = sc(df_c,"soxr_ox_fraction")
oxyr_fc_b = sc(df_b,"oxyr_fold_change"); oxyr_fc_c = sc(df_c,"oxyr_fold_change")
soxrs_fc_b= sc(df_b,"soxrs_fold_change");soxrs_fc_c= sc(df_c,"soxrs_fold_change")
dmg_b     = sc(df_b,"dna_damage_rate");  dmg_c  = sc(df_c,"dna_damage_rate")
cum_b     = sc(df_b,"cumulative_dna_damage"); cum_c = sc(df_c,"cumulative_dna_damage")
gr_b = col(df_b,"listeners__mass__instantaneous_growth_rate")*3600
gr_c = col(df_c,"listeners__mass__instantaneous_growth_rate")*3600

print("  Data loaded.\n")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 1 — H2O2 dynamics & scavenging enzymes  (2×2, 10×8)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 1: H₂O₂ dynamics …")
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.subplots_adjust(hspace=0.50, wspace=0.40,
                    left=0.12, right=0.95, top=0.92, bottom=0.10)
fig.suptitle("H₂O₂ Dynamics and Scavenging Enzymes",
             fontsize=13, fontweight="bold", y=0.97)

# A — H2O2 concentration over time
ax = axes[0,0]
ax.semilogy(t, safe(h2o2_uM_b), color=C_BASE, lw=1.8, label="Baseline (endogenous)")
ax.semilogy(t, safe(h2o2_uM_c), color=C_CHAL, lw=1.8, label="Challenge (100 µM/s)")
ax.axhline(0.02, color=C_GRAY, lw=0.8, ls="--", alpha=0.7,
           label="Steady-state ~20 nM (Imlay 2013)")
ax.set_xlabel("Time (min)"); ax.set_ylabel("[H₂O₂] (µM)")
ax.set_title("Intracellular H₂O₂ concentration")
ax.legend(fontsize=8); lbl(ax,"A")

# B — H2O2 bulk molecule count
ax = axes[0,1]
ax.semilogy(t, safe(h2o2_b), color=C_BASE, lw=1.8, label="Baseline")
ax.semilogy(t, safe(h2o2_c), color=C_CHAL, lw=1.8, label="Challenge")
ax.set_xlabel("Time (min)"); ax.set_ylabel("H₂O₂ molecules")
ax.set_title("H₂O₂ molecule count (bulk store)")
ax.legend(fontsize=8); lbl(ax,"B")

# C — KatG (HPI) enzyme count
ax = axes[1,0]
ax.semilogy(t, safe(katg_b), color=C_BASE, lw=1.8, label="Baseline")
ax.semilogy(t, safe(katg_c), color=C_CHAL, lw=1.8, label="Challenge")
ax.set_xlabel("Time (min)"); ax.set_ylabel("KatG (HPI) molecules")
ax.set_title("KatG (HPI) catalase count\n(kcat=200 s⁻¹, Km=3.9 mM)")
ax.legend(fontsize=8); lbl(ax,"C")

# D — KatE (HPII) enzyme count
ax = axes[1,1]
ax.semilogy(t, safe(kate_b), color=C_BASE, lw=1.8, label="Baseline")
ax.semilogy(t, safe(kate_c), color=C_CHAL, lw=1.8, label="Challenge")
ax.set_xlabel("Time (min)"); ax.set_ylabel("KatE (HPII) molecules")
ax.set_title("KatE (HPII) catalase count\n(kcat=53 s⁻¹, Km=40 mM)")
ax.legend(fontsize=8); lbl(ax,"D")

save(fig, "fig1_h2o2_dynamics")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 2 — OxyR & SoxRS transcriptional response  (2×2, 10×8)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 2: OxyR & SoxRS response …")
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.subplots_adjust(hspace=0.50, wspace=0.40,
                    left=0.12, right=0.95, top=0.92, bottom=0.10)
fig.suptitle("OxyR and SoxRS Transcriptional Response",
             fontsize=13, fontweight="bold", y=0.97)

# A — OxyR oxidised fraction
ax = axes[0,0]
ax.plot(t, oxyr_b, color=C_BASE, lw=1.8, label="Baseline")
ax.plot(t, oxyr_c, color=C_CHAL, lw=1.8, label="Challenge")
ax.axhline(0.5, color=C_GRAY, lw=0.8, ls="--", alpha=0.6, label="50% activation")
ax.set_xlabel("Time (min)"); ax.set_ylabel("OxyR oxidised fraction")
ax.set_title("OxyR activation\n(Kox=5 µM, Hill n=2, Zheng et al. 2001)")
ax.set_ylim(-0.05, 1.1); ax.legend(fontsize=8); lbl(ax,"A")

# B — SoxR oxidised fraction
ax = axes[0,1]
ax.plot(t, soxr_b, color=C_BASE, lw=1.8, label="Baseline")
ax.plot(t, soxr_c, color=C_CHAL, lw=1.8, label="Challenge")
ax.axhline(0.5, color=C_GRAY, lw=0.8, ls="--", alpha=0.6)
ax.set_xlabel("Time (min)"); ax.set_ylabel("SoxR oxidised fraction")
ax.set_title("SoxR activation\n(K=50 µM, Hill n=1.5)")
ax.set_ylim(-0.05, 1.1); ax.legend(fontsize=8); lbl(ax,"B")

# C — OxyR fold change (katG, ahpCF, dps upregulation)
ax = axes[1,0]
ax.plot(t, oxyr_fc_b, color=C_BASE, lw=1.8, label="Baseline")
ax.plot(t, oxyr_fc_c, color=C_CHAL, lw=1.8, label="Challenge")
ax.axhline(1.0, color=C_GRAY, lw=0.8, ls="--", alpha=0.5)
ax.set_xlabel("Time (min)"); ax.set_ylabel("Fold change")
ax.set_title("OxyR-driven gene upregulation\n(katG, ahpCF, dps — max 10×)")
ax.legend(fontsize=8); lbl(ax,"C")

# D — SoxRS fold change (sodA, sodB upregulation)
ax = axes[1,1]
ax.plot(t, soxrs_fc_b, color=C_BASE, lw=1.8, label="Baseline")
ax.plot(t, soxrs_fc_c, color=C_CHAL, lw=1.8, label="Challenge")
ax.axhline(1.0, color=C_GRAY, lw=0.8, ls="--", alpha=0.5)
ax.set_xlabel("Time (min)"); ax.set_ylabel("Fold change")
ax.set_title("SoxRS-driven gene upregulation\n(sodA, sodB — max 5×)")
ax.legend(fontsize=8); lbl(ax,"D")

save(fig, "fig2_oxyr_soxrs_response")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 3 — DNA damage & cell physiology  (2×2, 10×8)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 3: DNA damage & physiology …")
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.subplots_adjust(hspace=0.50, wspace=0.40,
                    left=0.12, right=0.95, top=0.92, bottom=0.10)
fig.suptitle("DNA Damage and Cell Physiology Under Oxidative Stress",
             fontsize=13, fontweight="bold", y=0.97)

# A — DNA damage rate (Fenton chemistry)
ax = axes[0,0]
ax.semilogy(t, safe(dmg_b), color=C_BASE, lw=1.8, label="Baseline")
ax.semilogy(t, safe(dmg_c), color=C_CHAL, lw=1.8, label="Challenge")
ax.set_xlabel("Time (min)"); ax.set_ylabel("DNA damage rate (a.u./s)")
ax.set_title("Fenton-mediated DNA damage rate\n(k=76 M⁻¹s⁻¹, [Fe²⁺]=10 µM, Imlay 2013)")
ax.legend(fontsize=8); lbl(ax,"A")

# B — Cumulative DNA damage
ax = axes[0,1]
ax.semilogy(t, safe(cum_b), color=C_BASE, lw=1.8, label="Baseline")
ax.semilogy(t, safe(cum_c), color=C_CHAL, lw=1.8, label="Challenge")
ax.set_xlabel("Time (min)"); ax.set_ylabel("Cumulative DNA damage (a.u.)")
ax.set_title("Cumulative Fenton-mediated DNA damage")
ax.legend(fontsize=8); lbl(ax,"B")

# C — NADPH pool (consumed by AhpCF)
ax = axes[1,0]
ax.semilogy(t, safe(nadph_b), color=C_BASE, lw=1.8, label="Baseline")
ax.semilogy(t, safe(nadph_c), color=C_CHAL, lw=1.8, label="Challenge")
ax.set_xlabel("Time (min)"); ax.set_ylabel("NADPH molecules")
ax.set_title("NADPH pool\n(consumed by AhpCF: 1 NADPH per H₂O₂)")
ax.legend(fontsize=8); lbl(ax,"C")

# D — Growth rate
ax = axes[1,1]
ax.semilogy(t, safe(gr_b, 1e-5), color=C_BASE, lw=1.8, label="Baseline")
ax.semilogy(t, safe(gr_c, 1e-5), color=C_CHAL, lw=1.8, label="Challenge")
ax.set_xlabel("Time (min)"); ax.set_ylabel("Growth rate (h⁻¹)")
ax.set_title("Instantaneous growth rate")
ax.legend(fontsize=8); lbl(ax,"D")

save(fig, "fig3_dna_damage_physiology")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 4 — Causal chain: H2O2 → OxyR → fold change  (1×3, 14×5)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 4: Causal chain …")
fig, axes = plt.subplots(1, 3, figsize=(13, 5))
fig.subplots_adjust(wspace=0.42, left=0.09, right=0.97, top=0.88, bottom=0.16)
fig.suptitle("Causal Chain: H₂O₂ → OxyR Activation → Antioxidant Gene Upregulation",
             fontsize=12, fontweight="bold", y=0.97)

# A — H2O2 µM
ax = axes[0]
ax.semilogy(t, safe(h2o2_uM_b), color=C_BASE, lw=1.8, label="Baseline")
ax.semilogy(t, safe(h2o2_uM_c), color=C_CHAL, lw=1.8, label="Challenge")
ax.set_xlabel("Time (min)"); ax.set_ylabel("[H₂O₂] (µM)")
ax.set_title("(1) H₂O₂ accumulation")
ax.legend(fontsize=8)
ax.annotate("→", xy=(1.0,0.5), xycoords="axes fraction",
            fontsize=18, color="black", ha="left", va="center")
lbl(ax,"A")

# B — OxyR activation
ax = axes[1]
ax.plot(t, oxyr_b, color=C_BASE, lw=1.8, label="Baseline")
ax.plot(t, oxyr_c, color=C_CHAL, lw=1.8, label="Challenge")
ax.set_xlabel("Time (min)"); ax.set_ylabel("OxyR oxidised fraction")
ax.set_title("(2) OxyR activation\n(Kox=5 µM, Hill n=2)")
ax.set_ylim(-0.05, 1.1); ax.legend(fontsize=8)
ax.annotate("→", xy=(1.0,0.5), xycoords="axes fraction",
            fontsize=18, color="black", ha="left", va="center")
lbl(ax,"B")

# C — Fold change
ax = axes[2]
ax.plot(t, oxyr_fc_b, color=C_BASE, lw=1.8, label="Baseline")
ax.plot(t, oxyr_fc_c, color=C_CHAL, lw=1.8, label="Challenge")
ax.axhline(1.0, color=C_GRAY, lw=0.8, ls="--", alpha=0.5)
ax.set_xlabel("Time (min)"); ax.set_ylabel("Fold change")
ax.set_title("(3) Antioxidant gene upregulation\n(katG, ahpCF, dps — max 10×)")
ax.legend(fontsize=8)
# Annotation boxes
for ax_, txt in [(axes[0], f"Base: {h2o2_uM_b.mean():.1f} µM\nChal: {h2o2_uM_c.mean():.1f} µM"),
                  (axes[1], f"Base: {oxyr_b.mean():.2f}\nChal: {oxyr_c.mean():.2f}"),
                  (axes[2], f"Base: {oxyr_fc_b.mean():.1f}×\nChal: {oxyr_fc_c.mean():.1f}×")]:
    ax_.text(0.97, 0.05, txt, transform=ax_.transAxes, fontsize=8,
             va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                       edgecolor=C_GRAY, alpha=0.9))
lbl(axes[2],"C")

save(fig, "fig4_causal_chain")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 5 — Summary bar chart  (1×1, 10×5)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 5: Summary bar chart …")

def _m(df, c):
    try: v=col(df,c); v=v[np.isfinite(v)]; return float(np.mean(v))
    except: return np.nan

metrics = {
    "H₂O₂\n(µM)":              (h2o2_uM_b.mean(),   h2o2_uM_c.mean()),
    "OxyR\nactivation":         (oxyr_b.mean(),       oxyr_c.mean()),
    "SoxR\nactivation":         (soxr_b.mean(),       soxr_c.mean()),
    "OxyR fold\nchange (×)":    (oxyr_fc_b.mean(),    oxyr_fc_c.mean()),
    "SoxRS fold\nchange (×)":   (soxrs_fc_b.mean(),   soxrs_fc_c.mean()),
    "DNA damage\nrate (a.u./s)":(dmg_b.mean(),        dmg_c.mean()),
    "Growth rate\n(h⁻¹)":       (gr_b[gr_b>0].mean(), gr_c[gr_c>0].mean()),
}

fig, ax = plt.subplots(figsize=(11, 5))
fig.subplots_adjust(bottom=0.22, left=0.10, right=0.97, top=0.88)
fig.suptitle("Oxidative Stress Response: Baseline vs H₂O₂ Challenge",
             fontsize=13, fontweight="bold", y=0.97)

x = np.arange(len(metrics)); w = 0.32
vals_b = [v[0] for v in metrics.values()]
vals_c = [v[1] for v in metrics.values()]
ax.bar(x-w/2, vals_b, w, color=C_BASE, label="Baseline (endogenous H₂O₂)", alpha=0.88,
       edgecolor="white", linewidth=0.4)
ax.bar(x+w/2, vals_c, w, color=C_CHAL, label="Challenge (100 µM/s H₂O₂)", alpha=0.88,
       edgecolor="white", linewidth=0.4)
ax.set_xticks(x)
ax.set_xticklabels(list(metrics.keys()), fontsize=9)
ax.set_ylabel("Value (see axis labels)")
ax.legend(fontsize=9)
for xi, (vb, vc) in zip(x, zip(vals_b, vals_c)):
    if vb > 0:
        pct = (vc-vb)/vb*100
        sign = "+" if pct>=0 else ""
        ax.text(xi, max(vb,vc)*1.05, f"{sign}{pct:.0f}%",
                ha="center", fontsize=8, fontweight="bold", color="black")
ax.text(-0.05, 1.04, "A", transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="top", ha="left")

save(fig, "fig5_summary_bars")

# ── Print text summary ────────────────────────────────────────────────────────
print()
print("="*65)
print("OXIDATIVE STRESS ANALYSIS COMPLETE")
print("="*65)
print(f"\n{'Metric':<40} {'Baseline':>10} {'Challenge':>10}")
print("-"*65)
rows = [
    ("H₂O₂ mean (µM)",          h2o2_uM_b.mean(),    h2o2_uM_c.mean()),
    ("H₂O₂ max (µM)",           h2o2_uM_b.max(),     h2o2_uM_c.max()),
    ("OxyR oxidised (mean)",     oxyr_b.mean(),        oxyr_c.mean()),
    ("SoxR oxidised (mean)",     soxr_b.mean(),        soxr_c.mean()),
    ("OxyR fold change (mean)",  oxyr_fc_b.mean(),     oxyr_fc_c.mean()),
    ("SoxRS fold change (mean)", soxrs_fc_b.mean(),    soxrs_fc_c.mean()),
    ("DNA damage rate (mean)",   dmg_b.mean(),         dmg_c.mean()),
    ("Cumulative DNA damage",    cum_b.max(),          cum_c.max()),
    ("Growth rate (h⁻¹)",        gr_b[gr_b>0].mean(), gr_c[gr_c>0].mean()),
]
for label, vb, vc in rows:
    pct = f"({(vc-vb)/vb*100:+.1f}%)" if vb>0 else ""
    print(f"  {label:<38} {vb:>10.4g} {vc:>10.4g}  {pct}")
print(f"\n  5 figures (PNG + PDF) saved to: {OUT_DIR}/")
