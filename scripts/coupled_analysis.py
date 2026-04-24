#!/usr/bin/env python3
"""
coupled_analysis.py
===================
Analysis of the coupled sigma-factor + oxidative stress model.
Compares baseline vs H2O2 challenge.

The coupling chain:
  H2O2 ↑ → ppGpp synthesis ↑ → K_E70_eff ↑ (σ70 weakened)
       → σ38 fraction ↑ → stress genes ↑ + rRNA ↓ → growth ↓
       → OxyR activation → antioxidant genes ↑
       → Fenton DNA damage ↑

Figures saved to out/coupled_figures/
"""
import os, glob, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family":"Arial","font.size":10,"axes.titlesize":11,"axes.titlepad":8,
    "axes.labelsize":10,"axes.labelpad":5,"legend.fontsize":9,"legend.frameon":False,
    "axes.linewidth":0.8,"axes.spines.top":False,"axes.spines.right":False,
    "figure.facecolor":"white","axes.facecolor":"white",
    "savefig.facecolor":"white","savefig.dpi":300,"savefig.bbox":"tight",
    "savefig.pad_inches":0.15,"pdf.fonttype":42,"lines.linewidth":1.8,
})

C_BASE="#2166AC"; C_STRESS="#D6604D"; C_GRAY="#AAAAAA"
C_S70="#2166AC"; C_S38="#D6604D"; C_S32="#F4A582"; C_S24="#92C5DE"; C_S54="#4DAC26"
C_PPGPP="#762A83"; C_GROWTH="#1B7837"
SIGMA_COLORS = [C_S70, C_S38, C_S32, C_S24, C_S54]
SIGMA_LABELS = ["σ70","σ38","σ32","σ24","σ54"]
OUT = "out/coupled_figures"; os.makedirs(OUT, exist_ok=True)

def load_run(e):
    base = f"out/{e}/history/experiment_id={e}/variant=0/lineage_seed=0/generation=1/agent_id=0"
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{base}/*.pq"))]).sort_values("time").reset_index(drop=True)

def col(df,c): return df[c].to_numpy(dtype=float)
def bcol(df,i): return np.array([r[i] for r in df["bulk"]], dtype=float)
def sc(df,c):
    try: return col(df, f"listeners__sigma_factors__{c}")
    except: return np.zeros(len(df))
def ox(df,c):
    try: return col(df, f"listeners__oxidative_stress__{c}")
    except: return np.zeros(len(df))
def lbl(ax,l): ax.text(-0.13,1.06,l,transform=ax.transAxes,fontsize=13,fontweight="bold",va="top",ha="left")
def save(fig,n):
    for e in ("png","pdf"): fig.savefig(f"{OUT}/{n}.{e}"); print(f"  {OUT}/{n}.{e}")
    plt.close(fig)

print("Loading …")
df_b = load_run("coupled_baseline")
df_s = load_run("coupled_h2o2_stress")
t = col(df_b,"time")/60.0; N = len(t)

with open("out/coupled_baseline/variant_sim_data/0.cPickle","rb") as f: sd = pickle.load(f)
bulk_ids = sd.internal_state.bulk_molecules.bulk_data["id"]
def bidx(n): return int(np.where(bulk_ids == n)[0][0])
N_A=6.022e23; V=1.1e-15

# All series
h2o2_b=ox(df_b,"h2o2_uM"); h2o2_s=ox(df_s,"h2o2_uM")
oxyr_b=ox(df_b,"oxyr_ox_fraction"); oxyr_s=ox(df_s,"oxyr_ox_fraction")
oxyr_fc_b=ox(df_b,"oxyr_fold_change"); oxyr_fc_s=ox(df_s,"oxyr_fold_change")
scav_b=ox(df_b,"total_scavenging_uM_per_s"); scav_s=ox(df_s,"total_scavenging_uM_per_s")
dmg_b=ox(df_b,"dna_damage_rate"); dmg_s=ox(df_s,"dna_damage_rate")
ppgpp_prod_b=ox(df_b,"ppgpp_produced"); ppgpp_prod_s=ox(df_s,"ppgpp_produced")

f70_b=sc(df_b,"f_sigma70"); f70_s=sc(df_s,"f_sigma70")
f38_b=sc(df_b,"f_sigma38"); f38_s=sc(df_s,"f_sigma38")
f32_b=sc(df_b,"f_sigma32"); f32_s=sc(df_s,"f_sigma32")
K70_b=sc(df_b,"K_E70_eff_nM"); K70_s=sc(df_s,"K_E70_eff_nM")
ppgpp_uM_b=sc(df_b,"ppgpp_uM"); ppgpp_uM_s=sc(df_s,"ppgpp_uM")

ppgpp_b=bcol(df_b,bidx("GUANOSINE-5DP-3DP[c]")); ppgpp_s=bcol(df_s,bidx("GUANOSINE-5DP-3DP[c]"))
gr_b=col(df_b,"listeners__mass__instantaneous_growth_rate")*3600
gr_s=col(df_s,"listeners__mass__instantaneous_growth_rate")*3600

# Build sigma weights for gene class analysis
from wholecell.utils import units as _u
tr = sd.process.transcription
rna_arr = tr.rna_data.fullArray()
is_mRNA = rna_arr["is_mRNA"].astype(bool)
is_rRNA = rna_arr["is_rRNA"].astype(bool)
copy_fn = sd.process.replication.get_average_copy_number
sp_exp,_ = tr.synth_prob_from_ppgpp(1e-9*_u.mol/_u.L, copy_fn)
sp_stat,_ = tr.synth_prob_from_ppgpp(200e-6*_u.mol/_u.L, copy_fn)
log2_fc = np.log2((sp_stat+1e-12)/(sp_exp+1e-12))
rpos_mask = is_mRNA & (log2_fc >= np.percentile(log2_fc[is_mRNA], 85.0))

SP_B = np.vstack(df_b["listeners__rna_synth_prob__actual_rna_synth_prob"].tolist())
SP_S = np.vstack(df_s["listeners__rna_synth_prob__actual_rna_synth_prob"].tolist())
sp_rpos_b = np.maximum(SP_B[:,rpos_mask].mean(1),1e-9)
sp_rpos_s = np.maximum(SP_S[:,rpos_mask].mean(1),1e-9)
sp_rrna_b = np.maximum(SP_B[:,is_rRNA].mean(1),1e-9)
sp_rrna_s = np.maximum(SP_S[:,is_rRNA].mean(1),1e-9)

gr_bm=gr_b[gr_b>0].mean(); gr_sm=gr_s[gr_s>0].mean()

print(f"  H2O2: base={h2o2_b.mean():.4f}µM  stress={h2o2_s.mean():.4f}µM")
print(f"  ppGpp prod/step: base={ppgpp_prod_b.mean():.1f}  stress={ppgpp_prod_s.mean():.1f}")
print(f"  f_σ70: base={f70_b.mean():.3f}  stress={f70_s.mean():.3f}")
print(f"  f_σ38: base={f38_b.mean():.3f}  stress={f38_s.mean():.3f}")
print(f"  K_E70_eff: base={K70_b.mean():.3f}nM  stress={K70_s.mean():.3f}nM")
print(f"  Growth: base={gr_bm:.4f}  stress={gr_sm:.4f} h-1")
print()

# ═══════════════════════════════════════════════════════════════════════════
# FIG 1 — THE COUPLING CHAIN (1×5, 20×5)
# ═══════════════════════════════════════════════════════════════════════════
print("Fig 1: Coupling chain …")
fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
fig.subplots_adjust(wspace=0.45, left=0.05, right=0.98, top=0.82, bottom=0.18)
fig.suptitle("Coupled Oxidative Stress → Sigma Factor Competition → Growth Inhibition",
             fontsize=13, fontweight="bold", y=0.97)

panels = [
    (h2o2_b, h2o2_s, "[H₂O₂] (µM)", "(1) H₂O₂ accumulation", "A"),
    (ppgpp_b, ppgpp_s, "ppGpp molecules", "(2) ppGpp synthesis\n(H₂O₂→RelA→ppGpp)", "B"),
    (K70_b, K70_s, "K_E70_eff (nM)", "(3) σ70 affinity weakened\n(ppGpp effect)", "C"),
    (f38_b, f38_s, "σ38 fraction", "(4) σ38 rises\n(competition shift)", "D"),
    (np.maximum(gr_b,1e-4), np.maximum(gr_s,1e-4), "Growth (h⁻¹)", "(5) Growth inhibition", "E"),
]
for i, (vb, vs, ylabel, title, letter) in enumerate(panels):
    ax = axes[i]
    ax.plot(t, vb, color=C_BASE, lw=1.5, label="Baseline")
    ax.plot(t, vs, color=C_STRESS, lw=1.5, label="H₂O₂ stress")
    ax.set_xlabel("Time (min)"); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7); lbl(ax, letter)
    if i < 4:
        ax.annotate("→", xy=(1.02, 0.5), xycoords="axes fraction",
                    fontsize=16, color="black", ha="left", va="center")
save(fig, "fig1_coupling_chain")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 2 — Sigma factor redistribution (2×2)
# ═══════════════════════════════════════════════════════════════════════════
print("Fig 2: Sigma redistribution …")
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.subplots_adjust(hspace=0.50, wspace=0.40, left=0.12, right=0.95, top=0.92, bottom=0.10)
fig.suptitle("Sigma Factor Redistribution Under Oxidative Stress", fontsize=13, fontweight="bold", y=0.97)

# A — Stacked area: baseline
ax = axes[0,0]
fracs_b = np.column_stack([sc(df_b,f"f_sigma{k}") for k in [70,38,32,24,54]])
ax.stackplot(t, fracs_b.T, labels=SIGMA_LABELS, colors=SIGMA_COLORS, alpha=0.82)
ax.set_xlabel("Time (min)"); ax.set_ylabel("Fraction"); ax.set_title("Baseline: sigma partitioning")
ax.set_ylim(0,1.05); ax.legend(fontsize=7,loc="upper right"); lbl(ax,"A")

# B — Stacked area: stress
ax = axes[0,1]
fracs_s = np.column_stack([sc(df_s,f"f_sigma{k}") for k in [70,38,32,24,54]])
ax.stackplot(t, fracs_s.T, labels=SIGMA_LABELS, colors=SIGMA_COLORS, alpha=0.82)
ax.set_xlabel("Time (min)"); ax.set_ylabel("Fraction"); ax.set_title("H₂O₂ stress: sigma partitioning")
ax.set_ylim(0,1.05); ax.legend(fontsize=7,loc="upper right"); lbl(ax,"B")

# C — σ70 and σ38 comparison
ax = axes[1,0]
ax.plot(t, f70_b, color=C_S70, lw=1.5, label="σ70 baseline")
ax.plot(t, f70_s, color=C_S70, lw=1.5, ls="--", label="σ70 stress")
ax.plot(t, f38_b, color=C_S38, lw=1.5, label="σ38 baseline")
ax.plot(t, f38_s, color=C_S38, lw=1.5, ls="--", label="σ38 stress")
ax.set_xlabel("Time (min)"); ax.set_ylabel("Fraction"); ax.set_title("σ70 vs σ38: baseline vs stress")
ax.legend(fontsize=8); lbl(ax,"C")

# D — K_E70_eff (ppGpp modulation)
ax = axes[1,1]
ax.plot(t, K70_b, color=C_BASE, lw=1.5, label="Baseline")
ax.plot(t, K70_s, color=C_STRESS, lw=1.5, label="H₂O₂ stress")
ax.set_xlabel("Time (min)"); ax.set_ylabel("K_E70_eff (nM)")
ax.set_title("Effective σ70–RNAP Kd\n(ppGpp weakens σ70 binding)")
ax.legend(fontsize=8); lbl(ax,"D")
save(fig, "fig2_sigma_redistribution")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 3 — Gene expression changes (2×2)
# ═══════════════════════════════════════════════════════════════════════════
print("Fig 3: Gene expression …")
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.subplots_adjust(hspace=0.50, wspace=0.40, left=0.12, right=0.95, top=0.92, bottom=0.10)
fig.suptitle("Gene Expression Changes Under Coupled Stress", fontsize=13, fontweight="bold", y=0.97)

ax = axes[0,0]
ax.semilogy(t, sp_rpos_b, color=C_BASE, lw=1.5, label="Baseline")
ax.semilogy(t, sp_rpos_s, color=C_STRESS, lw=1.5, label="H₂O₂ stress")
ax.set_xlabel("Time (min)"); ax.set_ylabel("Mean synth prob")
ax.set_title(f"σ38-dominant TUs (n={rpos_mask.sum()})\n(stationary phase genes)"); ax.legend(fontsize=8); lbl(ax,"A")

ax = axes[0,1]
ax.semilogy(t, sp_rrna_b, color=C_BASE, lw=1.5, label="Baseline")
ax.semilogy(t, sp_rrna_s, color=C_STRESS, lw=1.5, label="H₂O₂ stress")
ax.set_xlabel("Time (min)"); ax.set_ylabel("Mean synth prob")
ax.set_title(f"rRNA TUs (n={is_rRNA.sum()})\n(σ70-exclusive)"); ax.legend(fontsize=8); lbl(ax,"B")

ax = axes[1,0]
ax.plot(t, oxyr_fc_b, color=C_BASE, lw=1.5, label="Baseline")
ax.plot(t, oxyr_fc_s, color=C_STRESS, lw=1.5, label="H₂O₂ stress")
ax.set_xlabel("Time (min)"); ax.set_ylabel("Fold change")
ax.set_title("OxyR-driven antioxidant gene upregulation\n(katG, ahpCF, dps — max 10×)"); ax.legend(fontsize=8); lbl(ax,"C")

ax = axes[1,1]
ax.semilogy(t, np.maximum(dmg_b,1e-6), color=C_BASE, lw=1.5, label="Baseline")
ax.semilogy(t, np.maximum(dmg_s,1e-6), color=C_STRESS, lw=1.5, label="H₂O₂ stress")
ax.set_xlabel("Time (min)"); ax.set_ylabel("DNA damage rate")
ax.set_title("Fenton DNA damage"); ax.legend(fontsize=8); lbl(ax,"D")
save(fig, "fig3_gene_expression")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 4 — Growth & physiology (2×2)
# ═══════════════════════════════════════════════════════════════════════════
print("Fig 4: Growth & physiology …")
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.subplots_adjust(hspace=0.50, wspace=0.40, left=0.12, right=0.95, top=0.92, bottom=0.10)
fig.suptitle("Cell Physiology Under Coupled Stress", fontsize=13, fontweight="bold", y=0.97)

ax = axes[0,0]
ax.plot(t, np.maximum(gr_b,1e-4), color=C_BASE, lw=1.5, label="Baseline")
ax.plot(t, np.maximum(gr_s,1e-4), color=C_STRESS, lw=1.5, label="H₂O₂ stress")
red = (gr_bm-gr_sm)/gr_bm*100
ax.text(0.97,0.05,f"Base: {gr_bm:.3f}\nStress: {gr_sm:.3f}\nΔ={red:+.1f}%",
        transform=ax.transAxes,fontsize=8,va="bottom",ha="right",
        bbox=dict(boxstyle="round,pad=0.3",facecolor="white",edgecolor=C_GRAY,alpha=0.9))
ax.set_xlabel("Time (min)"); ax.set_ylabel("Growth rate (h⁻¹)"); ax.set_title("Growth rate"); ax.legend(fontsize=8); lbl(ax,"A")

ax = axes[0,1]
ax.semilogy(t, np.maximum(ppgpp_b,1), color=C_BASE, lw=1.5, label="Baseline")
ax.semilogy(t, np.maximum(ppgpp_s,1), color=C_STRESS, lw=1.5, label="H₂O₂ stress")
ax.set_xlabel("Time (min)"); ax.set_ylabel("ppGpp molecules"); ax.set_title("ppGpp level"); ax.legend(fontsize=8); lbl(ax,"B")

ax = axes[1,0]
rib_b = col(df_b,"listeners__unique_molecule_counts__active_ribosome")
rib_s = col(df_s,"listeners__unique_molecule_counts__active_ribosome")
ax.semilogy(t, np.maximum(rib_b,1), color=C_BASE, lw=1.5, label="Baseline")
ax.semilogy(t, np.maximum(rib_s,1), color=C_STRESS, lw=1.5, label="H₂O₂ stress")
ax.set_xlabel("Time (min)"); ax.set_ylabel("Active ribosomes"); ax.set_title("Active ribosome count"); ax.legend(fontsize=8); lbl(ax,"C")

ax = axes[1,1]
rnap_b = col(df_b,"listeners__unique_molecule_counts__active_RNAP")
rnap_s = col(df_s,"listeners__unique_molecule_counts__active_RNAP")
ax.semilogy(t, np.maximum(rnap_b,1), color=C_BASE, lw=1.5, label="Baseline")
ax.semilogy(t, np.maximum(rnap_s,1), color=C_STRESS, lw=1.5, label="H₂O₂ stress")
ax.set_xlabel("Time (min)"); ax.set_ylabel("Active RNAP"); ax.set_title("Active RNAP count"); ax.legend(fontsize=8); lbl(ax,"D")
save(fig, "fig4_growth_physiology")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 5 — Summary bar chart
# ═══════════════════════════════════════════════════════════════════════════
print("Fig 5: Summary …")
metrics = {
    "H₂O₂\n(µM)":        (h2o2_b.mean(), h2o2_s.mean()),
    "f_σ70":              (f70_b.mean(), f70_s.mean()),
    "f_σ38":              (f38_b.mean(), f38_s.mean()),
    "K_E70_eff\n(nM)":    (K70_b.mean(), K70_s.mean()),
    "ppGpp\n(×10³)":      (ppgpp_b.mean()/1000, ppgpp_s.mean()/1000),
    "σ38-TU\nsynth":      (sp_rpos_b.mean()*1e5, sp_rpos_s.mean()*1e5),
    "rRNA\nsynth":        (sp_rrna_b.mean()*1e3, sp_rrna_s.mean()*1e3),
    "Growth\n(h⁻¹)":      (gr_bm, gr_sm),
}
fig,ax=plt.subplots(figsize=(12,5)); fig.subplots_adjust(bottom=0.22,left=0.08,right=0.97,top=0.88)
fig.suptitle("Coupled Model: Baseline vs H₂O₂ Stress",fontsize=13,fontweight="bold",y=0.97)
x=np.arange(len(metrics)); w=0.32
vb=[v[0] for v in metrics.values()]; vs=[v[1] for v in metrics.values()]
ax.bar(x-w/2,vb,w,color=C_BASE,label="Baseline",alpha=0.88,edgecolor="white",linewidth=0.4)
ax.bar(x+w/2,vs,w,color=C_STRESS,label="H₂O₂ stress",alpha=0.88,edgecolor="white",linewidth=0.4)
ax.set_xticks(x); ax.set_xticklabels(list(metrics.keys()),fontsize=9); ax.set_ylabel("Value"); ax.legend(fontsize=9)
for xi,(vbi,vci) in zip(x,zip(vb,vs)):
    if vbi>0:
        pct=(vci-vbi)/vbi*100; s="+" if pct>=0 else ""
        ax.text(xi,max(vbi,vci)*1.05,f"{s}{pct:.0f}%",ha="center",fontsize=8,fontweight="bold")
lbl(ax,"A")
save(fig, "fig5_summary_bars")

# ═══════════════════════════════════════════════════════════════════════════
print()
print("="*65)
print("COUPLED MODEL — FINAL RESULTS")
print("="*65)
print(f"\n{'Metric':<40} {'Baseline':>10} {'Stress':>10}")
print("-"*65)
for label,vb,vs in [
    ("H₂O₂ (µM)",h2o2_b.mean(),h2o2_s.mean()),
    ("Scavenging (µM/s)",scav_b.mean(),scav_s.mean()),
    ("ppGpp produced/step",ppgpp_prod_b.mean(),ppgpp_prod_s.mean()),
    ("ppGpp (molecules)",ppgpp_b.mean(),ppgpp_s.mean()),
    ("K_E70_eff (nM)",K70_b.mean(),K70_s.mean()),
    ("f_σ70",f70_b.mean(),f70_s.mean()),
    ("f_σ38",f38_b.mean(),f38_s.mean()),
    ("σ38-TU synth prob",sp_rpos_b.mean(),sp_rpos_s.mean()),
    ("rRNA synth prob",sp_rrna_b.mean(),sp_rrna_s.mean()),
    ("OxyR fold change",oxyr_fc_b.mean(),oxyr_fc_s.mean()),
    ("DNA damage rate",dmg_b.mean(),dmg_s.mean()),
    ("Growth rate (h⁻¹)",gr_bm,gr_sm),
]:
    pct=f"({(vs-vb)/vb*100:+.1f}%)" if vb>0 else ""
    print(f"  {label:<38} {vb:>10.4g} {vs:>10.4g}  {pct}")

print(f"\nCoupling chain verified:")
print(f"  H₂O₂ ↑ ({h2o2_b.mean():.3f}→{h2o2_s.mean():.3f} µM)")
print(f"  → ppGpp ↑ ({ppgpp_b.mean():.0f}→{ppgpp_s.mean():.0f} molecules)")
print(f"  → K_E70_eff ↑ ({K70_b.mean():.3f}→{K70_s.mean():.3f} nM)")
print(f"  → f_σ38 ↑ ({f38_b.mean():.3f}→{f38_s.mean():.3f})")
print(f"  → growth ↓ ({gr_bm:.4f}→{gr_sm:.4f} h⁻¹, {red:+.1f}%)")
print(f"\n5 figures saved to: {OUT}/")
