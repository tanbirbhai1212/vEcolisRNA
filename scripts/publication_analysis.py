#!/usr/bin/env python3
"""
publication_analysis.py
=======================
Publication-quality comparison of:
  1. Original TranscriptInitiation  (original_transcript_wcm)
  2. Sigma-Factor TranscriptInitiation (sigma_factor_transcript_wcm)

White background, Nature/PLOS style, 300 dpi, proper fonts.
Figures saved to out/publication_figures/
"""
import os, glob, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.ticker import LogLocator, LogFormatter, AutoMinorLocator
from scipy.stats import mannwhitneyu, gaussian_kde, linregress, pearsonr
warnings.filterwarnings("ignore")

# ── Publication style ─────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "Arial",
    "font.size":          9,
    "axes.titlesize":     10,
    "axes.labelsize":     9,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
    "legend.fontsize":    8,
    "figure.dpi":         300,
    "axes.linewidth":     0.8,
    "xtick.major.width":  0.8,
    "ytick.major.width":  0.8,
    "xtick.minor.width":  0.5,
    "ytick.minor.width":  0.5,
    "xtick.direction":    "out",
    "ytick.direction":    "out",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.facecolor":   "white",
    "axes.facecolor":     "white",
    "savefig.facecolor":  "white",
    "savefig.bbox":       "tight",
    "savefig.dpi":        300,
    "pdf.fonttype":       42,   # editable text in Illustrator
    "ps.fonttype":        42,
})

# ── Colour palette (colour-blind friendly, Nature style) ─────────────────────
C_ORIG  = "#2166AC"   # blue  — original model
C_SIGMA = "#D6604D"   # red   — sigma factor model
C_S70   = "#2166AC"   # σ70 RpoD
C_S38   = "#D6604D"   # σ38 RpoS
C_S32   = "#F4A582"   # σ32 RpoH
C_S24   = "#92C5DE"   # σ24 RpoE
C_S54   = "#4DAC26"   # σ54 RpoN
C_GRAY  = "#888888"
C_LIGHT = "#DDDDDD"

SIGMA_COLORS = [C_S70, C_S38, C_S32, C_S24, C_S54]
SIGMA_LABELS = ["σ70 (RpoD)", "σ38 (RpoS)", "σ32 (RpoH)", "σ24 (RpoE)", "σ54 (RpoN)"]

OUT_DIR = "out/publication_figures"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Bulk indices ──────────────────────────────────────────────────────────────
IDX = dict(APORNAP=690, RPOD=12004, RPOS=12008, RPOH=12006,
           RPOE=12005, RPON=12007, PPGPP=10012, ATP=796, GTP=10000)

# ── Helpers ───────────────────────────────────────────────────────────────────
def load_run(exp_id):
    base = (f"out/{exp_id}/history/experiment_id={exp_id}"
            f"/variant=0/lineage_seed=0/generation=1/agent_id=0")
    dfs = [pd.read_parquet(f) for f in sorted(glob.glob(f"{base}/*.pq"))]
    return pd.concat(dfs).sort_values("time").reset_index(drop=True)

def col(df, c):   return df[c].to_numpy(dtype=float)
def bcol(df, i):  return np.array([r[i] for r in df["bulk"]], dtype=float)
def sc(df, c):
    try:    return col(df, f"listeners__sigma_factors__{c}")
    except: return np.zeros(len(df))
def safe(v, fl=1e-9): return np.maximum(np.asarray(v, dtype=float), fl)
def sp_mat(df):   return np.vstack(df["listeners__rna_synth_prob__actual_rna_synth_prob"].tolist())

def panel_label(ax, letter, x=-0.12, y=1.05):
    """Add bold panel letter (A, B, C …) in top-left corner."""
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=12, fontweight="bold", va="top", ha="left")

def save(fig, name):
    p = f"{OUT_DIR}/{name}"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {p}")

def cohens_d(a, b):
    a, b = np.asarray(a,float), np.asarray(b,float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a)<2 or len(b)<2: return np.nan
    ps = np.sqrt((np.var(a,ddof=1)+np.var(b,ddof=1))/2)
    return (np.mean(b)-np.mean(a))/ps if ps else np.nan

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data …")
df_o = load_run("original_transcript_wcm")
df_s = load_run("sigma_factor_transcript_wcm")
t    = col(df_o, "time") / 60.0   # convert to minutes for readability
N    = len(t)

with open("out/sigma_factor_transcript_wcm/variant_sim_data/0.cPickle","rb") as f:
    sd = pickle.load(f)
tr      = sd.process.transcription
rna_arr = tr.rna_data.fullArray()
is_mRNA = rna_arr["is_mRNA"].astype(bool)
is_rRNA = rna_arr["is_rRNA"].astype(bool)
is_tRNA = rna_arr["is_tRNA"].astype(bool)
is_rProt= rna_arr["includes_ribosomal_protein"].astype(bool)

# Build sigma weights
from wholecell.utils import units as _u
copy_fn = sd.process.replication.get_average_copy_number
sp_exp,  _ = tr.synth_prob_from_ppgpp(1e-9  *_u.mol/_u.L, copy_fn)
sp_stat, _ = tr.synth_prob_from_ppgpp(200e-6*_u.mol/_u.L, copy_fn)
log2_fc     = np.log2((sp_stat+1e-12)/(sp_exp+1e-12))
thresh_rpos = np.percentile(log2_fc[is_mRNA], 85.0)
thresh_rpod = np.percentile(log2_fc[is_mRNA], 50.0)
rpos_mask   = is_mRNA & (log2_fc >= thresh_rpos)
rpod_mask   = is_mRNA & (log2_fc <= thresh_rpod)

print(f"  σ38-dominant TUs: {rpos_mask.sum()}  σ70-dominant: {rpod_mask.sum()}  rRNA: {is_rRNA.sum()}")

print("  Pre-computing synth prob matrices …")
SP_O = sp_mat(df_o)
SP_S = sp_mat(df_s)

def mean_sp(sp, mask):
    return safe(sp[:,mask].mean(1)) if mask.sum() else np.full(N,1e-9)

sp_rpos_o = mean_sp(SP_O, rpos_mask)
sp_rpos_s = mean_sp(SP_S, rpos_mask)
sp_rpod_o = mean_sp(SP_O, rpod_mask)
sp_rpod_s = mean_sp(SP_S, rpod_mask)
sp_rrna_o = mean_sp(SP_O, is_rRNA)
sp_rrna_s = mean_sp(SP_S, is_rRNA)
sp_rprot_o= mean_sp(SP_O, is_rProt)
sp_rprot_s= mean_sp(SP_S, is_rProt)

print("  Ready.\n")
# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Sigma factor dynamics (3×2, 7×5 inches)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 1: Sigma factor dynamics …")
fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.0))
fig.subplots_adjust(hspace=0.45, wspace=0.38)

# A — All 5 sigma fractions stacked area
ax = axes[0, 0]
fracs = np.column_stack([sc(df_s, f"f_sigma{k}") for k in [70,38,32,24,54]])
ax.stackplot(t, fracs.T, labels=SIGMA_LABELS, colors=SIGMA_COLORS, alpha=0.85)
ax.set_xlabel("Time (min)")
ax.set_ylabel("Holoenzyme fraction")
ax.set_title("Sigma factor partitioning")
ax.set_ylim(0, 1)
ax.legend(loc="upper right", fontsize=6, frameon=False)
panel_label(ax, "A")

# B — σ70 vs σ38 over time
ax = axes[0, 1]
ax.plot(t, sc(df_s,"f_sigma70"), color=C_S70, lw=1.2, label="σ70 (RpoD)")
ax.plot(t, sc(df_s,"f_sigma38"), color=C_S38, lw=1.2, label="σ38 (RpoS)")
ax.set_xlabel("Time (min)")
ax.set_ylabel("Holoenzyme fraction")
ax.set_title("σ70 vs σ38 competition")
ax.legend(frameon=False)
panel_label(ax, "B")

# C — ppGpp concentration
ax = axes[0, 2]
ppgpp_uM = sc(df_s, "ppgpp_uM")
ax.plot(t, ppgpp_uM, color="#555555", lw=1.2)
ax.set_xlabel("Time (min)")
ax.set_ylabel("ppGpp (µM)")
ax.set_title("ppGpp concentration")
panel_label(ax, "C")

# D — K_E70_eff (ppGpp modulation of σ70 affinity)
ax = axes[1, 0]
K70 = sc(df_s, "K_E70_eff_nM")
ax.plot(t, K70, color=C_S70, lw=1.2)
ax.set_xlabel("Time (min)")
ax.set_ylabel("$K_{d,σ70}^{eff}$ (nM)")
ax.set_title("Effective σ70–RNAP affinity")
panel_label(ax, "D")

# E — Es70 and EsS holoenzyme counts
ax = axes[1, 1]
ax.plot(t, sc(df_s,"Es70_count"), color=C_S70, lw=1.2, label="E·σ70")
ax.plot(t, sc(df_s,"EsS_count"),  color=C_S38, lw=1.2, label="E·σ38")
ax.set_xlabel("Time (min)")
ax.set_ylabel("Holoenzyme count")
ax.set_title("Holoenzyme molecule counts")
ax.legend(frameon=False)
panel_label(ax, "E")

# F — Phase indicator (0=exponential, 1=stationary)
ax = axes[1, 2]
phase = sc(df_s, "phase")
ax.fill_between(t, phase, alpha=0.4, color=C_S38, label="Stationary phase index")
ax.plot(t, phase, color=C_S38, lw=1.0)
ax.set_xlabel("Time (min)")
ax.set_ylabel("Phase index (0–1)")
ax.set_title("Growth phase indicator")
ax.set_ylim(-0.05, 1.1)
ax.legend(frameon=False, fontsize=7)
panel_label(ax, "F")

save(fig, "fig1_sigma_dynamics.pdf")
save(fig, "fig1_sigma_dynamics.png")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Gene class synthesis probabilities (2×2, 6×5 inches)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 2: Gene class synthesis probabilities …")
fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0))
fig.subplots_adjust(hspace=0.45, wspace=0.38)

panels_sp = [
    (sp_rpos_o, sp_rpos_s, "σ38-dominant TUs\n(stationary phase genes, n=470)", "A"),
    (sp_rpod_o, sp_rpod_s, "σ70-dominant TUs\n(housekeeping genes, n=1564)",    "B"),
    (sp_rrna_o, sp_rrna_s, "rRNA TUs\n(σ70-only, n=7)",                          "C"),
    (sp_rprot_o,sp_rprot_s,"Ribosomal protein TUs\n(n=42)",                      "D"),
]
for ax, (vo, vs, title, lbl) in zip(axes.flat, panels_sp):
    ax.semilogy(t, vo, color=C_ORIG,  lw=1.2, label="Original", zorder=3)
    ax.semilogy(t, vs, color=C_SIGMA, lw=1.2, label="Sigma factor", ls="--", zorder=3)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Mean synth. prob.")
    ax.set_title(title, fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    panel_label(ax, lbl)

save(fig, "fig2_gene_class_synth_probs.pdf")
save(fig, "fig2_gene_class_synth_probs.png")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3 — RNAP & RNA dynamics (2×3, 7.5×5 inches)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 3: RNAP & RNA dynamics …")
fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.0))
fig.subplots_adjust(hspace=0.45, wspace=0.38)

def twin_plot(ax, vo, vs, ylabel, lbl):
    ax.semilogy(t, safe(vo), color=C_ORIG,  lw=1.2, label="Original")
    ax.semilogy(t, safe(vs), color=C_SIGMA, lw=1.2, label="Sigma factor", ls="--")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=7)
    panel_label(ax, lbl)

twin_plot(axes[0,0],
    col(df_o,"listeners__unique_molecule_counts__active_RNAP"),
    col(df_s,"listeners__unique_molecule_counts__active_RNAP"),
    "Active RNAP", "A")
axes[0,0].set_title("Active RNAP count")

twin_plot(axes[0,1],
    safe(col(df_o,"listeners__rnap_data__did_initialize"),1),
    safe(col(df_s,"listeners__rnap_data__did_initialize"),1),
    "Initiations / timestep", "B")
axes[0,1].set_title("RNAP initiations")

twin_plot(axes[0,2],
    col(df_o,"listeners__unique_molecule_counts__RNA"),
    col(df_s,"listeners__unique_molecule_counts__RNA"),
    "Total RNA molecules", "C")
axes[0,2].set_title("Total RNA count")

# mRNA, rRNA, tRNA mass
ax = axes[1,0]
for rna_type, col_, ls, lbl_ in [
    ("mRna","#2166AC","-","mRNA"),
    ("rRna","#D6604D","--","rRNA"),
    ("tRna","#4DAC26",":","tRNA"),
]:
    ax.semilogy(t, safe(col(df_o,f"listeners__mass__{rna_type}_mass")),
                color=col_, lw=1.2, ls=ls, label=f"{lbl_} Orig")
    ax.semilogy(t, safe(col(df_s,f"listeners__mass__{rna_type}_mass")),
                color=col_, lw=1.2, ls=ls, alpha=0.5, label=f"{lbl_} Sigma")
ax.set_xlabel("Time (min)")
ax.set_ylabel("Mass (fg)")
ax.set_title("RNA mass by type")
ax.legend(frameon=False, fontsize=6, ncol=2)
panel_label(ax, "D")

twin_plot(axes[1,1],
    safe(col(df_o,"listeners__transcript_elongation_listener__count_NTPs_used"),1),
    safe(col(df_s,"listeners__transcript_elongation_listener__count_NTPs_used"),1),
    "NTPs / timestep", "E")
axes[1,1].set_title("NTP consumption")

twin_plot(axes[1,2],
    safe(col(df_o,"listeners__rna_degradation_listener__nucleotides_from_degradation"),1),
    safe(col(df_s,"listeners__rna_degradation_listener__nucleotides_from_degradation"),1),
    "Nucleotides / timestep", "F")
axes[1,2].set_title("RNA degradation")

save(fig, "fig3_rnap_rna_dynamics.pdf")
save(fig, "fig3_rnap_rna_dynamics.png")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Cell growth & physiology (2×2, 6×5 inches)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 4: Cell growth …")
fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0))
fig.subplots_adjust(hspace=0.45, wspace=0.38)

panels_gr = [
    (col(df_o,"listeners__mass__cell_mass"),
     col(df_s,"listeners__mass__cell_mass"),
     "Cell mass (fg)", "A", False),
    (col(df_o,"listeners__mass__protein_mass"),
     col(df_s,"listeners__mass__protein_mass"),
     "Protein mass (fg)", "B", False),
    (col(df_o,"listeners__mass__instantaneous_growth_rate")*3600,
     col(df_s,"listeners__mass__instantaneous_growth_rate")*3600,
     "Growth rate (h⁻¹)", "C", True),
    (col(df_o,"listeners__unique_molecule_counts__active_ribosome"),
     col(df_s,"listeners__unique_molecule_counts__active_ribosome"),
     "Active ribosomes", "D", False),
]
for ax, (vo, vs, ylabel, lbl, clip_neg) in zip(axes.flat, panels_gr):
    if clip_neg:
        vo = np.maximum(vo, 1e-5)
        vs = np.maximum(vs, 1e-5)
    ax.semilogy(t, safe(vo,1e-5), color=C_ORIG,  lw=1.2, label="Original")
    ax.semilogy(t, safe(vs,1e-5), color=C_SIGMA, lw=1.2, label="Sigma factor", ls="--")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=7)
    panel_label(ax, lbl)

save(fig, "fig4_cell_growth.pdf")
save(fig, "fig4_cell_growth.png")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Volcano + scatter (1×2, 7×3.5 inches)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 5: Volcano & scatter …")
fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.8))
fig.subplots_adjust(wspace=0.38)

mean_o = SP_O.mean(0)
mean_s = SP_S.mean(0)
x  = np.log2(np.maximum(mean_o, 1e-12))
fc = np.log2(np.maximum(mean_s,1e-12)) - np.log2(np.maximum(mean_o,1e-12))

# A — Volcano
ax = axes[0]
other = ~rpos_mask & ~is_rRNA & ~is_tRNA & ~is_rProt
ax.scatter(x[other],    fc[other],    c=C_LIGHT, s=2, alpha=0.5, linewidths=0, zorder=1)
ax.scatter(x[rpod_mask],fc[rpod_mask],c=C_S70,   s=3, alpha=0.6, linewidths=0, zorder=2, label=f"σ70-dominant (n={rpod_mask.sum()})")
ax.scatter(x[rpos_mask],fc[rpos_mask],c=C_S38,   s=3, alpha=0.8, linewidths=0, zorder=3, label=f"σ38-dominant (n={rpos_mask.sum()})")
ax.scatter(x[is_rRNA],  fc[is_rRNA],  c=C_S70,   s=25, alpha=1.0, linewidths=0.5,
           edgecolors="black", marker="D", zorder=4, label=f"rRNA (n={is_rRNA.sum()})")
ax.scatter(x[is_rProt], fc[is_rProt], c=C_S32,   s=5, alpha=0.8, linewidths=0, zorder=3, label=f"Ribosomal protein (n={is_rProt.sum()})")
ax.axhline(0,  color="black", lw=0.6, ls="--", alpha=0.4)
ax.axhline(1,  color=C_S38,   lw=0.5, ls=":",  alpha=0.5)
ax.axhline(-1, color=C_S70,   lw=0.5, ls=":",  alpha=0.5)
n_up   = int((fc>1).sum())
n_down = int((fc<-1).sum())
ax.text(0.97, 0.97, f"↑>2×: {n_up}\n↓>2×: {n_down}",
        transform=ax.transAxes, fontsize=7, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=C_GRAY, alpha=0.9))
ax.set_xlabel("log₂(mean synth. prob., Original)")
ax.set_ylabel("log₂(fold change, Sigma / Original)")
ax.set_title("Per-TU synthesis probability change")
ax.legend(frameon=False, fontsize=6, markerscale=1.5)
panel_label(ax, "A")

# B — log-log scatter
ax = axes[1]
ax.scatter(mean_o[other],    mean_s[other],    c=C_LIGHT, s=2, alpha=0.5, linewidths=0, zorder=1)
ax.scatter(mean_o[rpod_mask],mean_s[rpod_mask],c=C_S70,   s=3, alpha=0.6, linewidths=0, zorder=2)
ax.scatter(mean_o[rpos_mask],mean_s[rpos_mask],c=C_S38,   s=3, alpha=0.8, linewidths=0, zorder=3, label="σ38-dominant")
ax.scatter(mean_o[is_rRNA],  mean_s[is_rRNA],  c=C_S70,   s=25, alpha=1.0, linewidths=0.5,
           edgecolors="black", marker="D", zorder=4, label="rRNA")
lims = [max(mean_o[mean_o>0].min(), 1e-10), mean_o.max()*1.2]
ax.plot(lims, lims, color="black", lw=0.8, ls="--", alpha=0.5, label="y = x")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Synth. prob. — Original")
ax.set_ylabel("Synth. prob. — Sigma factor")
ax.set_title("Synthesis probability correlation")
ax.legend(frameon=False, fontsize=7)
# Pearson r in log space
valid = (mean_o > 1e-12) & (mean_s > 1e-12)
r, _ = pearsonr(np.log10(mean_o[valid]), np.log10(mean_s[valid]))
ax.text(0.05, 0.97, f"r = {r:.4f}", transform=ax.transAxes,
        fontsize=8, va="top", style="italic")
panel_label(ax, "B")

save(fig, "fig5_volcano_scatter.pdf")
save(fig, "fig5_volcano_scatter.png")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 6 — Synth prob heatmap (1×2, 8×4 inches)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 6: Heatmap …")
top50 = np.argsort(SP_O.mean(0))[::-1][:50]
fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.0))
fig.subplots_adjust(wspace=0.08)

norm = mcolors.LogNorm(vmin=1e-6, vmax=1e-2)
cmap = plt.cm.YlOrRd   # publication-friendly warm colormap

for ax, mat, title, lbl in [
    (axes[0], SP_O, "Original TranscriptInitiation", "A"),
    (axes[1], SP_S, "Sigma-Factor TranscriptInitiation", "B"),
]:
    sub = np.maximum(mat[:, top50].T, 1e-8)
    im = ax.imshow(sub, aspect="auto", cmap=cmap, norm=norm,
                   extent=[t[0], t[-1], 0, 50])
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("TU rank (top 50 by mean synth. prob.)" if lbl=="A" else "")
    ax.set_title(title, fontsize=9)
    panel_label(ax, lbl)

cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
cb.set_label("Synthesis probability", fontsize=8)
cb.ax.tick_params(labelsize=7)

save(fig, "fig6_heatmap.pdf")
save(fig, "fig6_heatmap.png")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 7 — Statistical tests (1×3, 8×3.5 inches)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 7: Statistical tests …")
from scipy import stats as scipy_stats

fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.8))
fig.subplots_adjust(wspace=0.42)

# A — KDE distributions for σ38-dominant TUs
ax = axes[0]
for sp_, col_, lbl in [(SP_O,C_ORIG,"Original"),(SP_S,C_SIGMA,"Sigma factor")]:
    vals = sp_[:,rpos_mask].ravel()
    vals = vals[vals > 1e-12]
    xg = np.logspace(-8, -1, 300)
    try:
        kde = gaussian_kde(np.log10(vals), bw_method=0.25)
        y = kde(np.log10(xg))
        ax.plot(xg, y, color=col_, lw=1.5, label=lbl)
        ax.fill_between(xg, y, alpha=0.2, color=col_)
    except: pass
stat, pval = mannwhitneyu(SP_O[:,rpos_mask].ravel(), SP_S[:,rpos_mask].ravel(), alternative="two-sided")
ax.set_xscale("log")
ax.set_xlabel("Synthesis probability")
ax.set_ylabel("Density")
ax.set_title("σ38-dominant TUs\n(stationary phase genes)")
ax.legend(frameon=False, fontsize=7)
ax.text(0.97, 0.97, f"p = {pval:.1e}", transform=ax.transAxes,
        fontsize=7, va="top", ha="right", style="italic")
panel_label(ax, "A")

# B — KDE distributions for rRNA TUs
ax = axes[1]
for sp_, col_, lbl in [(SP_O,C_ORIG,"Original"),(SP_S,C_SIGMA,"Sigma factor")]:
    vals = sp_[:,is_rRNA].ravel()
    vals = vals[vals > 1e-12]
    xg = np.logspace(-4, 0, 300)
    try:
        kde = gaussian_kde(np.log10(vals), bw_method=0.25)
        y = kde(np.log10(xg))
        ax.plot(xg, y, color=col_, lw=1.5, label=lbl)
        ax.fill_between(xg, y, alpha=0.2, color=col_)
    except: pass
stat2, pval2 = mannwhitneyu(SP_O[:,is_rRNA].ravel(), SP_S[:,is_rRNA].ravel(), alternative="two-sided")
ax.set_xscale("log")
ax.set_xlabel("Synthesis probability")
ax.set_ylabel("Density")
ax.set_title("rRNA TUs\n(σ70-only)")
ax.legend(frameon=False, fontsize=7)
ax.text(0.97, 0.97, f"p = {pval2:.1e}", transform=ax.transAxes,
        fontsize=7, va="top", ha="right", style="italic")
panel_label(ax, "B")

# C — Cohen's d effect sizes
ax = axes[2]
metrics = {
    "f_σ38":         (np.zeros(N),                                    sc(df_s,"f_sigma38")),
    "σ38-TU\nsynth": (sp_rpos_o,                                      sp_rpos_s),
    "rRNA\nsynth":   (sp_rrna_o,                                      sp_rrna_s),
    "Active\nRNAP":  (col(df_o,"listeners__unique_molecule_counts__active_RNAP"),
                      col(df_s,"listeners__unique_molecule_counts__active_RNAP")),
    "mRNA\nmass":    (col(df_o,"listeners__mass__mRna_mass"),
                      col(df_s,"listeners__mass__mRna_mass")),
    "rRNA\nmass":    (col(df_o,"listeners__mass__rRna_mass"),
                      col(df_s,"listeners__mass__rRna_mass")),
    "Growth\nrate":  (col(df_o,"listeners__mass__instantaneous_growth_rate"),
                      col(df_s,"listeners__mass__instantaneous_growth_rate")),
}
d_vals = [cohens_d(a,b) for a,b in metrics.values()]
bar_c  = [C_SIGMA if d>0 else C_ORIG for d in d_vals]
xp = np.arange(len(metrics))
bars = ax.bar(xp, d_vals, color=bar_c, width=0.6, edgecolor="white", linewidth=0.3)
ax.axhline(0, color="black", lw=0.8)
ax.axhline( 0.5, color=C_GRAY, lw=0.5, ls=":", alpha=0.7)
ax.axhline(-0.5, color=C_GRAY, lw=0.5, ls=":", alpha=0.7)
ax.set_xticks(xp)
ax.set_xticklabels(list(metrics.keys()), fontsize=7)
ax.set_ylabel("Cohen's d (Sigma − Original)")
ax.set_title("Effect sizes")
for xi, dv in zip(xp, d_vals):
    if np.isfinite(dv) and abs(dv) > 0.05:
        ax.text(xi, dv+(0.04 if dv>=0 else -0.08), f"{dv:.2f}",
                ha="center", fontsize=6.5, color="black")
panel_label(ax, "C")

save(fig, "fig7_statistics.pdf")
save(fig, "fig7_statistics.png")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 8 — Summary comparison bar chart (1×1, 5×4 inches)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 8: Summary bar chart …")

def _m(df, c):
    try: v=col(df,c); v=v[np.isfinite(v)]; return float(np.mean(v))
    except: return np.nan
def _bm(df, i): return float(np.mean(bcol(df,i)))

metrics_bar = {
    "Growth rate\n(h⁻¹)":          (_m(df_o,"listeners__mass__instantaneous_growth_rate")*3600,
                                     _m(df_s,"listeners__mass__instantaneous_growth_rate")*3600),
    "Active RNAP\n(×10²)":         (_m(df_o,"listeners__unique_molecule_counts__active_RNAP")/100,
                                     _m(df_s,"listeners__unique_molecule_counts__active_RNAP")/100),
    "Active ribosomes\n(×10³)":    (_m(df_o,"listeners__unique_molecule_counts__active_ribosome")/1000,
                                     _m(df_s,"listeners__unique_molecule_counts__active_ribosome")/1000),
    "rRNA mass\n(fg)":             (_m(df_o,"listeners__mass__rRna_mass"),
                                     _m(df_s,"listeners__mass__rRna_mass")),
    "mRNA mass\n(fg)":             (_m(df_o,"listeners__mass__mRna_mass"),
                                     _m(df_s,"listeners__mass__mRna_mass")),
    "σ38-TU synth\n(×10⁻⁵)":      (float(sp_rpos_o.mean())*1e5,
                                     float(sp_rpos_s.mean())*1e5),
    "rRNA synth\n(×10⁻³)":        (float(sp_rrna_o.mean())*1e3,
                                     float(sp_rrna_s.mean())*1e3),
}

fig, ax = plt.subplots(figsize=(7.0, 4.0))
fig.subplots_adjust(bottom=0.22)

x = np.arange(len(metrics_bar))
w = 0.35
labels = list(metrics_bar.keys())
vals_o = [v[0] for v in metrics_bar.values()]
vals_s = [v[1] for v in metrics_bar.values()]

bars_o = ax.bar(x - w/2, vals_o, w, color=C_ORIG,  label="Original",      alpha=0.85, edgecolor="white", linewidth=0.3)
bars_s = ax.bar(x + w/2, vals_s, w, color=C_SIGMA, label="Sigma factor",  alpha=0.85, edgecolor="white", linewidth=0.3)

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Value (see axis labels for units)")
ax.set_title("Whole-cell model comparison: Original vs Sigma-Factor TranscriptInitiation")
ax.legend(frameon=False)

# Annotate % change
for xi, (vo, vs) in zip(x, zip(vals_o, vals_s)):
    if vo > 0:
        pct = (vs - vo) / vo * 100
        ymax = max(vo, vs)
        ax.text(xi, ymax * 1.04, f"{pct:+.1f}%",
                ha="center", fontsize=6.5, color="black")

panel_label(ax, "A", x=-0.06, y=1.02)
save(fig, "fig8_summary_bars.pdf")
save(fig, "fig8_summary_bars.png")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 9 — Sigma factor counts (2×2, 6×5 inches)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 9: Sigma factor molecule counts …")
fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0))
fig.subplots_adjust(hspace=0.45, wspace=0.38)

sigma_panels = [
    ("RPOD", C_S70, "σ70 (RpoD)", "A"),
    ("RPOS", C_S38, "σ38 (RpoS)", "B"),
    ("RPOH", C_S32, "σ32 (RpoH)", "C"),
    ("RPOE", C_S24, "σ24 (RpoE)", "D"),
]
for ax, (key, col_, lbl_title, lbl) in zip(axes.flat, sigma_panels):
    idx = IDX[key]
    ax.semilogy(t, safe(bcol(df_o,idx)), color=C_ORIG,  lw=1.2, label="Original")
    ax.semilogy(t, safe(bcol(df_s,idx)), color=col_,    lw=1.2, ls="--", label=f"Sigma ({lbl_title})")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Molecule count")
    ax.set_title(f"{lbl_title} count")
    ax.legend(frameon=False, fontsize=7)
    panel_label(ax, lbl)

save(fig, "fig9_sigma_counts.pdf")
save(fig, "fig9_sigma_counts.png")

# ═══════════════════════════════════════════════════════════════════════════
# Print summary
# ═══════════════════════════════════════════════════════════════════════════
print()
print("=" * 65)
print("PUBLICATION ANALYSIS COMPLETE")
print("=" * 65)
print(f"\n{'Metric':<35} {'Original':>12} {'Sigma Factor':>12}")
print("-" * 65)
rows_txt = [
    ("Growth rate (h⁻¹)",
     _m(df_o,"listeners__mass__instantaneous_growth_rate")*3600,
     _m(df_s,"listeners__mass__instantaneous_growth_rate")*3600),
    ("Active RNAP",
     _m(df_o,"listeners__unique_molecule_counts__active_RNAP"),
     _m(df_s,"listeners__unique_molecule_counts__active_RNAP")),
    ("Active ribosomes",
     _m(df_o,"listeners__unique_molecule_counts__active_ribosome"),
     _m(df_s,"listeners__unique_molecule_counts__active_ribosome")),
    ("rRNA mass (fg)",
     _m(df_o,"listeners__mass__rRna_mass"),
     _m(df_s,"listeners__mass__rRna_mass")),
    ("mRNA mass (fg)",
     _m(df_o,"listeners__mass__mRna_mass"),
     _m(df_s,"listeners__mass__mRna_mass")),
    ("σ38-TU synth prob",  float(sp_rpos_o.mean()), float(sp_rpos_s.mean())),
    ("rRNA synth prob",    float(sp_rrna_o.mean()),  float(sp_rrna_s.mean())),
    ("f_σ70",              float("nan"),              float(sc(df_s,"f_sigma70").mean())),
    ("f_σ38",              float("nan"),              float(sc(df_s,"f_sigma38").mean())),
]
for name, vo, vs in rows_txt:
    pct = f"({(vs-vo)/vo*100:+.1f}%)" if np.isfinite(vo) and vo>0 else ""
    print(f"  {name:<33} {vo:>12.4g} {vs:>12.4g} {pct}")

print(f"\n  Synth prob correlation (log):  r = {r:.4f}")
print(f"  Mann-Whitney p (σ38-TU):       {pval:.2e}")
print(f"  Mann-Whitney p (rRNA):         {pval2:.2e}")
print(f"\n  9 figures (PNG + PDF) saved to: {OUT_DIR}/")
