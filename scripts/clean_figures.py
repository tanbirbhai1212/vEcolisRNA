#!/usr/bin/env python3
"""
clean_figures.py
================
Publication-quality figures — white background, generous spacing,
no overlapping text or panels.
Saved to out/clean_figures/ as PNG (300 dpi) and PDF.
"""
import os, glob, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import mannwhitneyu, gaussian_kde, pearsonr
warnings.filterwarnings("ignore")

# ── Global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":          "Arial",
    "font.size":            11,
    "axes.titlesize":       12,
    "axes.titlepad":        10,
    "axes.labelsize":       11,
    "axes.labelpad":        6,
    "xtick.labelsize":      10,
    "ytick.labelsize":      10,
    "xtick.major.pad":      4,
    "ytick.major.pad":      4,
    "legend.fontsize":      9,
    "legend.frameon":       False,
    "legend.borderpad":     0.4,
    "legend.labelspacing":  0.3,
    "axes.linewidth":       0.9,
    "xtick.major.width":    0.9,
    "ytick.major.width":    0.9,
    "xtick.direction":      "out",
    "ytick.direction":      "out",
    "axes.spines.top":      False,
    "axes.spines.right":    False,
    "figure.facecolor":     "white",
    "axes.facecolor":       "white",
    "savefig.facecolor":    "white",
    "savefig.dpi":          300,
    "savefig.bbox":         "tight",
    "savefig.pad_inches":   0.15,
    "pdf.fonttype":         42,
    "ps.fonttype":          42,
    "lines.linewidth":      1.6,
})

# ── Colour palette (colour-blind safe) ───────────────────────────────────────
C_ORIG  = "#2166AC"   # blue  — original
C_SIGMA = "#D6604D"   # red   — sigma factor
C_S70   = "#2166AC"   # σ70
C_S38   = "#D6604D"   # σ38
C_S32   = "#F4A582"   # σ32
C_S24   = "#92C5DE"   # σ24
C_S54   = "#4DAC26"   # σ54
C_GRAY  = "#AAAAAA"
C_LGRAY = "#E8E8E8"

SIGMA_COLORS = [C_S70, C_S38, C_S32, C_S24, C_S54]
SIGMA_LABELS = ["σ70 (RpoD)", "σ38 (RpoS)", "σ32 (RpoH)", "σ24 (RpoE)", "σ54 (RpoN)"]

OUT_DIR = "out/clean_figures"
os.makedirs(OUT_DIR, exist_ok=True)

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

def label(ax, letter, x=-0.14, y=1.06):
    """Bold panel letter top-left, outside axes."""
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top", ha="left")

def save(fig, name):
    for ext in ("png", "pdf"):
        p = f"{OUT_DIR}/{name}.{ext}"
        fig.savefig(p)
        print(f"  Saved: {p}")
    plt.close(fig)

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
t    = col(df_o, "time") / 60.0          # seconds → minutes
N    = len(t)

with open("out/sigma_factor_transcript_wcm/variant_sim_data/0.cPickle","rb") as f:
    sd = pickle.load(f)
tr      = sd.process.transcription
rna_arr = tr.rna_data.fullArray()
is_mRNA = rna_arr["is_mRNA"].astype(bool)
is_rRNA = rna_arr["is_rRNA"].astype(bool)
is_tRNA = rna_arr["is_tRNA"].astype(bool)
is_rProt= rna_arr["includes_ribosomal_protein"].astype(bool)

from wholecell.utils import units as _u
copy_fn = sd.process.replication.get_average_copy_number
sp_exp,  _ = tr.synth_prob_from_ppgpp(1e-9  *_u.mol/_u.L, copy_fn)
sp_stat, _ = tr.synth_prob_from_ppgpp(200e-6*_u.mol/_u.L, copy_fn)
log2_fc     = np.log2((sp_stat+1e-12)/(sp_exp+1e-12))
thresh_rpos = np.percentile(log2_fc[is_mRNA], 85.0)
thresh_rpod = np.percentile(log2_fc[is_mRNA], 50.0)
rpos_mask   = is_mRNA & (log2_fc >= thresh_rpos)
rpod_mask   = is_mRNA & (log2_fc <= thresh_rpod)

print("  Pre-computing synth prob matrices …")
SP_O = sp_mat(df_o)
SP_S = sp_mat(df_s)

def msp(sp, mask):
    return safe(sp[:,mask].mean(1)) if mask.sum() else np.full(N,1e-9)

sp_rpos_o = msp(SP_O, rpos_mask);  sp_rpos_s = msp(SP_S, rpos_mask)
sp_rpod_o = msp(SP_O, rpod_mask);  sp_rpod_s = msp(SP_S, rpod_mask)
sp_rrna_o = msp(SP_O, is_rRNA);    sp_rrna_s = msp(SP_S, is_rRNA)
sp_rprot_o= msp(SP_O, is_rProt);   sp_rprot_s= msp(SP_S, is_rProt)

IDX = {}
bulk_ids = sd.internal_state.bulk_molecules.bulk_data["id"]
for k,v in {"RPOD":"RPOD-MONOMER[c]","RPOS":"RPOS-MONOMER[c]",
            "RPOH":"RPOH-MONOMER[c]","RPOE":"RPOE-MONOMER[c]",
            "RPON":"RPON-MONOMER[c]","PPGPP":"GUANOSINE-5DP-3DP[c]",
            "APORNAP":"APORNAP-CPLX[c]"}.items():
    m = np.where(bulk_ids == v)[0]
    if len(m): IDX[k] = int(m[0])

print("  Ready.\n")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Sigma factor dynamics  (3 rows × 2 cols, very spacious)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 1: Sigma factor dynamics …")
fig, axes = plt.subplots(3, 2, figsize=(10, 12))
fig.subplots_adjust(hspace=0.55, wspace=0.40,
                    left=0.12, right=0.95, top=0.94, bottom=0.07)
fig.suptitle("Sigma Factor Competition During Exponential Growth",
             fontsize=14, fontweight="bold", y=0.98)

# A — stacked area: all 5 fractions
ax = axes[0, 0]
fracs = np.column_stack([sc(df_s, f"f_sigma{k}") for k in [70,38,32,24,54]])
ax.stackplot(t, fracs.T, labels=SIGMA_LABELS, colors=SIGMA_COLORS, alpha=0.82)
ax.set_xlabel("Time (min)")
ax.set_ylabel("Holoenzyme fraction")
ax.set_title("Sigma factor partitioning of core RNAP")
ax.set_ylim(0, 1.05)
ax.legend(loc="upper right", fontsize=8, ncol=1,
          bbox_to_anchor=(1.0, 1.0), frameon=False)
label(ax, "A")

# B — σ70 vs σ38 line plot
ax = axes[0, 1]
ax.plot(t, sc(df_s,"f_sigma70"), color=C_S70, lw=1.8, label="σ70 (RpoD) — housekeeping")
ax.plot(t, sc(df_s,"f_sigma38"), color=C_S38, lw=1.8, label="σ38 (RpoS) — stationary/stress")
ax.set_xlabel("Time (min)")
ax.set_ylabel("Holoenzyme fraction")
ax.set_title("σ70 vs σ38 competition")
ax.set_ylim(0, 0.85)
ax.legend(loc="upper right", fontsize=9)
label(ax, "B")

# C — ppGpp concentration
ax = axes[1, 0]
ax.plot(t, sc(df_s,"ppgpp_uM"), color="#555555", lw=1.6)
ax.set_xlabel("Time (min)")
ax.set_ylabel("ppGpp (µM)")
ax.set_title("ppGpp concentration (sigma model)")
ax.set_ylim(bottom=0)
label(ax, "C")

# D — K_E70_eff
ax = axes[1, 1]
ax.plot(t, sc(df_s,"K_E70_eff_nM"), color=C_S70, lw=1.6)
ax.set_xlabel("Time (min)")
ax.set_ylabel(r"$K_{d,\sigma70}^{eff}$ (nM)")
ax.set_title("Effective σ70–RNAP dissociation constant\n(ppGpp weakens σ70 binding)")
label(ax, "D")

# E — Es70 and EsS holoenzyme counts
ax = axes[2, 0]
ax.plot(t, sc(df_s,"Es70_count"), color=C_S70, lw=1.6, label="E·σ70 holoenzyme")
ax.plot(t, sc(df_s,"EsS_count"),  color=C_S38, lw=1.6, label="E·σ38 holoenzyme")
ax.set_xlabel("Time (min)")
ax.set_ylabel("Molecule count")
ax.set_title("Holoenzyme molecule counts")
ax.legend(loc="upper right", fontsize=9)
label(ax, "E")

# F — phase indicator
ax = axes[2, 1]
phase = sc(df_s,"phase")
ax.fill_between(t, phase, alpha=0.35, color=C_S38)
ax.plot(t, phase, color=C_S38, lw=1.6)
ax.set_xlabel("Time (min)")
ax.set_ylabel("Phase index")
ax.set_title("Growth phase index\n(0 = exponential,  1 = stationary)")
ax.set_ylim(-0.05, 1.15)
ax.axhline(0.5, color=C_GRAY, lw=0.8, ls="--", alpha=0.6)
label(ax, "F")

save(fig, "fig1_sigma_dynamics")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Gene class synthesis probabilities  (2×2, spacious)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 2: Gene class synthesis probabilities …")
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.subplots_adjust(hspace=0.50, wspace=0.40,
                    left=0.12, right=0.95, top=0.92, bottom=0.10)
fig.suptitle("RNA Synthesis Probabilities by Gene Class:\nOriginal vs Sigma-Factor Model",
             fontsize=14, fontweight="bold", y=0.98)

panels = [
    (sp_rpos_o, sp_rpos_s,
     f"σ38-dominant TUs  (n = {rpos_mask.sum()}, stationary-phase genes)",  "A"),
    (sp_rpod_o, sp_rpod_s,
     f"σ70-dominant TUs  (n = {rpod_mask.sum()}, housekeeping genes)",       "B"),
    (sp_rrna_o, sp_rrna_s,
     f"rRNA TUs  (n = {is_rRNA.sum()}, σ70-exclusive)",                      "C"),
    (sp_rprot_o, sp_rprot_s,
     f"Ribosomal protein TUs  (n = {is_rProt.sum()})",                       "D"),
]
for ax, (vo, vs, title, lbl) in zip(axes.flat, panels):
    ax.semilogy(t, vo, color=C_ORIG,  lw=1.8, label="Original")
    ax.semilogy(t, vs, color=C_SIGMA, lw=1.8, ls="--", label="Sigma factor")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Mean synthesis probability")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="best", fontsize=9)
    label(ax, lbl)

save(fig, "fig2_gene_class_synth_probs")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3 — RNAP & RNA dynamics  (3×2, spacious)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 3: RNAP & RNA dynamics …")
fig, axes = plt.subplots(3, 2, figsize=(10, 12))
fig.subplots_adjust(hspace=0.55, wspace=0.40,
                    left=0.12, right=0.95, top=0.94, bottom=0.07)
fig.suptitle("RNAP & RNA Dynamics: Original vs Sigma-Factor Model",
             fontsize=14, fontweight="bold", y=0.98)

def twin_line(ax, vo, vs, ylabel, title, lbl):
    ax.semilogy(t, safe(vo), color=C_ORIG,  lw=1.8, label="Original")
    ax.semilogy(t, safe(vs), color=C_SIGMA, lw=1.8, ls="--", label="Sigma factor")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    label(ax, lbl)

twin_line(axes[0,0],
    col(df_o,"listeners__unique_molecule_counts__active_RNAP"),
    col(df_s,"listeners__unique_molecule_counts__active_RNAP"),
    "Count", "Active RNAP count", "A")

twin_line(axes[0,1],
    safe(col(df_o,"listeners__rnap_data__did_initialize"),1),
    safe(col(df_s,"listeners__rnap_data__did_initialize"),1),
    "Initiations / timestep", "RNAP initiations per timestep", "B")

twin_line(axes[1,0],
    col(df_o,"listeners__unique_molecule_counts__RNA"),
    col(df_s,"listeners__unique_molecule_counts__RNA"),
    "Total RNA molecules", "Total RNA molecule count", "C")

# mRNA / rRNA / tRNA mass — separate lines per type
ax = axes[1,1]
for rna_type, col_, ls, lbl_ in [
    ("mRna","#2166AC","-","mRNA"),
    ("rRna","#D6604D","--","rRNA"),
    ("tRna","#4DAC26",":","tRNA"),
]:
    ax.semilogy(t, safe(col(df_o,f"listeners__mass__{rna_type}_mass")),
                color=col_, lw=1.6, ls=ls, label=f"{lbl_} — Original")
    ax.semilogy(t, safe(col(df_s,f"listeners__mass__{rna_type}_mass")),
                color=col_, lw=1.6, ls=ls, alpha=0.45, label=f"{lbl_} — Sigma")
ax.set_xlabel("Time (min)")
ax.set_ylabel("Mass (fg)")
ax.set_title("RNA mass by type")
ax.legend(loc="lower right", fontsize=8, ncol=2)
label(ax, "D")

twin_line(axes[2,0],
    safe(col(df_o,"listeners__transcript_elongation_listener__count_NTPs_used"),1),
    safe(col(df_s,"listeners__transcript_elongation_listener__count_NTPs_used"),1),
    "NTPs / timestep", "NTP consumption per timestep", "E")

twin_line(axes[2,1],
    safe(col(df_o,"listeners__rna_degradation_listener__nucleotides_from_degradation"),1),
    safe(col(df_s,"listeners__rna_degradation_listener__nucleotides_from_degradation"),1),
    "Nucleotides / timestep", "RNA degradation per timestep", "F")

save(fig, "fig3_rnap_rna_dynamics")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Cell growth & physiology  (2×2, spacious)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 4: Cell growth …")
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.subplots_adjust(hspace=0.50, wspace=0.40,
                    left=0.12, right=0.95, top=0.92, bottom=0.10)
fig.suptitle("Cell Growth & Physiology: Original vs Sigma-Factor Model",
             fontsize=14, fontweight="bold", y=0.98)

panels_gr = [
    (col(df_o,"listeners__mass__cell_mass"),
     col(df_s,"listeners__mass__cell_mass"),
     "Cell mass (fg)", "Cell mass over time", "A"),
    (col(df_o,"listeners__mass__protein_mass"),
     col(df_s,"listeners__mass__protein_mass"),
     "Protein mass (fg)", "Protein mass over time", "B"),
    (np.maximum(col(df_o,"listeners__mass__instantaneous_growth_rate")*3600, 1e-5),
     np.maximum(col(df_s,"listeners__mass__instantaneous_growth_rate")*3600, 1e-5),
     "Growth rate (h⁻¹)", "Instantaneous growth rate", "C"),
    (col(df_o,"listeners__unique_molecule_counts__active_ribosome"),
     col(df_s,"listeners__unique_molecule_counts__active_ribosome"),
     "Active ribosomes", "Active ribosome count", "D"),
]
for ax, (vo, vs, ylabel, title, lbl) in zip(axes.flat, panels_gr):
    ax.semilogy(t, safe(vo,1e-5), color=C_ORIG,  lw=1.8, label="Original")
    ax.semilogy(t, safe(vs,1e-5), color=C_SIGMA, lw=1.8, ls="--", label="Sigma factor")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    label(ax, lbl)

save(fig, "fig4_cell_growth")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Sigma factor molecule counts  (2×2, spacious)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 5: Sigma factor molecule counts …")
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.subplots_adjust(hspace=0.50, wspace=0.40,
                    left=0.12, right=0.95, top=0.92, bottom=0.10)
fig.suptitle("Sigma Factor Molecule Counts: Original vs Sigma-Factor Model",
             fontsize=14, fontweight="bold", y=0.98)

sigma_panels = [
    ("RPOD", C_S70, "σ70 (RpoD) — housekeeping", "A"),
    ("RPOS", C_S38, "σ38 (RpoS) — stationary/stress", "B"),
    ("RPOH", C_S32, "σ32 (RpoH) — heat shock", "C"),
    ("RPOE", C_S24, "σ24 (RpoE) — envelope stress", "D"),
]
for ax, (key, col_, title, lbl) in zip(axes.flat, sigma_panels):
    idx = IDX[key]
    ax.semilogy(t, safe(bcol(df_o,idx)), color=C_ORIG,  lw=1.8, label="Original")
    ax.semilogy(t, safe(bcol(df_s,idx)), color=col_,    lw=1.8, ls="--", label=f"Sigma factor")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Molecule count")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    label(ax, lbl)

save(fig, "fig5_sigma_factor_counts")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 6 — Volcano plot + log-log scatter  (1×2, wide)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 6: Volcano & scatter …")
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
fig.subplots_adjust(wspace=0.42, left=0.10, right=0.96, top=0.88, bottom=0.14)
fig.suptitle("Per-TU Synthesis Probability: Sigma-Factor vs Original Model",
             fontsize=14, fontweight="bold", y=0.97)

mean_o = SP_O.mean(0)
mean_s = SP_S.mean(0)
x  = np.log2(np.maximum(mean_o, 1e-12))
fc = np.log2(np.maximum(mean_s,1e-12)) - np.log2(np.maximum(mean_o,1e-12))

# A — Volcano
ax = axes[0]
other = ~rpos_mask & ~is_rRNA & ~is_tRNA & ~is_rProt
ax.scatter(x[other],     fc[other],     c=C_LGRAY, s=4,  alpha=0.6, linewidths=0, zorder=1, label="Other mRNA")
ax.scatter(x[rpod_mask], fc[rpod_mask], c=C_S70,   s=5,  alpha=0.6, linewidths=0, zorder=2, label=f"σ70-dominant (n={rpod_mask.sum()})")
ax.scatter(x[rpos_mask], fc[rpos_mask], c=C_S38,   s=5,  alpha=0.8, linewidths=0, zorder=3, label=f"σ38-dominant (n={rpos_mask.sum()})")
ax.scatter(x[is_rRNA],   fc[is_rRNA],   c=C_S70,   s=60, alpha=1.0, linewidths=0.8,
           edgecolors="black", marker="D", zorder=5, label=f"rRNA (n={is_rRNA.sum()})")
ax.scatter(x[is_rProt],  fc[is_rProt],  c=C_S32,   s=6,  alpha=0.8, linewidths=0, zorder=3, label=f"Ribosomal protein (n={is_rProt.sum()})")
ax.axhline(0,  color="black", lw=0.8, ls="--", alpha=0.4)
ax.axhline( 1, color=C_S38,   lw=0.7, ls=":",  alpha=0.5)
ax.axhline(-1, color=C_S70,   lw=0.7, ls=":",  alpha=0.5)
n_up   = int((fc>1).sum())
n_down = int((fc<-1).sum())
ax.text(0.97, 0.97, f"↑ >2×: {n_up} TUs\n↓ >2×: {n_down} TUs",
        transform=ax.transAxes, fontsize=9, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor=C_GRAY, alpha=0.9))
ax.set_xlabel("log₂(mean synthesis probability, Original)")
ax.set_ylabel("log₂(fold change, Sigma / Original)")
ax.set_title("Volcano plot: per-TU fold change")
ax.legend(loc="lower left", fontsize=8, markerscale=1.5)
label(ax, "A")

# B — log-log scatter
ax = axes[1]
ax.scatter(mean_o[other],     mean_s[other],     c=C_LGRAY, s=4,  alpha=0.6, linewidths=0, zorder=1)
ax.scatter(mean_o[rpod_mask], mean_s[rpod_mask], c=C_S70,   s=5,  alpha=0.6, linewidths=0, zorder=2, label="σ70-dominant")
ax.scatter(mean_o[rpos_mask], mean_s[rpos_mask], c=C_S38,   s=5,  alpha=0.8, linewidths=0, zorder=3, label="σ38-dominant")
ax.scatter(mean_o[is_rRNA],   mean_s[is_rRNA],   c=C_S70,   s=60, alpha=1.0, linewidths=0.8,
           edgecolors="black", marker="D", zorder=5, label="rRNA")
lims = [max(mean_o[mean_o>0].min(), 1e-10), mean_o.max()*1.5]
ax.plot(lims, lims, color="black", lw=0.9, ls="--", alpha=0.45, label="y = x (no change)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Mean synthesis probability — Original")
ax.set_ylabel("Mean synthesis probability — Sigma factor")
ax.set_title("Synthesis probability correlation")
valid = (mean_o > 1e-12) & (mean_s > 1e-12)
r, _ = pearsonr(np.log10(mean_o[valid]), np.log10(mean_s[valid]))
ax.text(0.05, 0.97, f"Pearson r = {r:.4f}  (log scale)",
        transform=ax.transAxes, fontsize=9, va="top", style="italic")
ax.legend(loc="lower right", fontsize=8, markerscale=1.5)
label(ax, "B")

save(fig, "fig6_volcano_scatter")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 7 — Synthesis probability heatmap  (1×2, wide)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 7: Heatmap …")
top50 = np.argsort(SP_O.mean(0))[::-1][:50]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
fig.subplots_adjust(wspace=0.12, left=0.08, right=0.92, top=0.88, bottom=0.14)
fig.suptitle("RNA Synthesis Probability Heatmap — Top 50 TUs (log colour scale)",
             fontsize=14, fontweight="bold", y=0.97)

norm = mcolors.LogNorm(vmin=1e-6, vmax=1e-2)
cmap = plt.cm.YlOrRd

for ax, mat, title, lbl in [
    (axes[0], SP_O, "Original TranscriptInitiation",       "A"),
    (axes[1], SP_S, "Sigma-Factor TranscriptInitiation",   "B"),
]:
    sub = np.maximum(mat[:, top50].T, 1e-8)
    im = ax.imshow(sub, aspect="auto", cmap=cmap, norm=norm,
                   extent=[t[0], t[-1], 0.5, 50.5])
    ax.set_xlabel("Time (min)", fontsize=11)
    ax.set_ylabel("TU rank (1 = highest mean synth. prob.)" if lbl=="A" else "", fontsize=10)
    ax.set_title(title, fontsize=12)
    label(ax, lbl)

cb = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.02)
cb.set_label("Synthesis probability", fontsize=10)
cb.ax.tick_params(labelsize=9)

save(fig, "fig7_heatmap")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 8 — Statistical tests  (1×3, wide)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 8: Statistical tests …")
fig, axes = plt.subplots(1, 3, figsize=(14, 5.5))
fig.subplots_adjust(wspace=0.48, left=0.09, right=0.97, top=0.88, bottom=0.16)
fig.suptitle("Statistical Comparison: Original vs Sigma-Factor Model",
             fontsize=14, fontweight="bold", y=0.97)

# A — KDE: σ38-dominant TUs
ax = axes[0]
for sp_, col_, lbl in [(SP_O,C_ORIG,"Original"),(SP_S,C_SIGMA,"Sigma factor")]:
    vals = sp_[:,rpos_mask].ravel()
    vals = vals[vals > 1e-12]
    xg = np.logspace(-8, -1, 300)
    try:
        kde = gaussian_kde(np.log10(vals), bw_method=0.25)
        y = kde(np.log10(xg))
        ax.plot(xg, y, color=col_, lw=2.0, label=lbl)
        ax.fill_between(xg, y, alpha=0.18, color=col_)
    except: pass
stat, pval = mannwhitneyu(SP_O[:,rpos_mask].ravel(),
                          SP_S[:,rpos_mask].ravel(), alternative="two-sided")
ax.set_xscale("log")
ax.set_xlabel("Synthesis probability")
ax.set_ylabel("Density")
ax.set_title(f"σ38-dominant TUs\n(stationary-phase genes,  n = {rpos_mask.sum()})")
ax.legend(loc="upper left", fontsize=9)
ax.text(0.97, 0.97, f"Mann-Whitney\np = {pval:.1e}",
        transform=ax.transAxes, fontsize=9, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor=C_GRAY, alpha=0.9))
label(ax, "A")

# B — KDE: rRNA TUs
ax = axes[1]
for sp_, col_, lbl in [(SP_O,C_ORIG,"Original"),(SP_S,C_SIGMA,"Sigma factor")]:
    vals = sp_[:,is_rRNA].ravel()
    vals = vals[vals > 1e-12]
    xg = np.logspace(-4, 0, 300)
    try:
        kde = gaussian_kde(np.log10(vals), bw_method=0.25)
        y = kde(np.log10(xg))
        ax.plot(xg, y, color=col_, lw=2.0, label=lbl)
        ax.fill_between(xg, y, alpha=0.18, color=col_)
    except: pass
stat2, pval2 = mannwhitneyu(SP_O[:,is_rRNA].ravel(),
                             SP_S[:,is_rRNA].ravel(), alternative="two-sided")
ax.set_xscale("log")
ax.set_xlabel("Synthesis probability")
ax.set_ylabel("Density")
ax.set_title(f"rRNA TUs\n(σ70-exclusive,  n = {is_rRNA.sum()})")
ax.legend(loc="upper left", fontsize=9)
ax.text(0.97, 0.97, f"Mann-Whitney\np = {pval2:.1e}",
        transform=ax.transAxes, fontsize=9, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor=C_GRAY, alpha=0.9))
label(ax, "B")

# C — Cohen's d
ax = axes[2]
metrics = {
    "f_σ38":            (np.zeros(N),                                    sc(df_s,"f_sigma38")),
    "σ38-TU\nsynth":    (sp_rpos_o,                                      sp_rpos_s),
    "rRNA\nsynth":      (sp_rrna_o,                                      sp_rrna_s),
    "Active\nRNAP":     (col(df_o,"listeners__unique_molecule_counts__active_RNAP"),
                         col(df_s,"listeners__unique_molecule_counts__active_RNAP")),
    "mRNA\nmass":       (col(df_o,"listeners__mass__mRna_mass"),
                         col(df_s,"listeners__mass__mRna_mass")),
    "rRNA\nmass":       (col(df_o,"listeners__mass__rRna_mass"),
                         col(df_s,"listeners__mass__rRna_mass")),
    "Growth\nrate":     (col(df_o,"listeners__mass__instantaneous_growth_rate"),
                         col(df_s,"listeners__mass__instantaneous_growth_rate")),
}
d_vals = [cohens_d(a,b) for a,b in metrics.values()]
bar_c  = [C_SIGMA if d>0 else C_ORIG for d in d_vals]
xp = np.arange(len(metrics))
bars = ax.bar(xp, d_vals, color=bar_c, width=0.55,
              edgecolor="white", linewidth=0.4)
ax.axhline(0,    color="black", lw=0.9)
ax.axhline( 0.5, color=C_GRAY,  lw=0.7, ls=":", alpha=0.7)
ax.axhline(-0.5, color=C_GRAY,  lw=0.7, ls=":", alpha=0.7)
ax.set_xticks(xp)
ax.set_xticklabels(list(metrics.keys()), fontsize=9)
ax.set_ylabel("Cohen's d  (Sigma − Original)")
ax.set_title("Effect sizes")
for xi, dv in zip(xp, d_vals):
    if np.isfinite(dv) and abs(dv) > 0.05:
        yoff = 0.05 if dv >= 0 else -0.12
        ax.text(xi, dv+yoff, f"{dv:.2f}", ha="center", fontsize=8.5, color="black")
label(ax, "C")

save(fig, "fig8_statistics")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 9 — Summary bar chart  (single panel, wide)
# ═══════════════════════════════════════════════════════════════════════════
print("Figure 9: Summary bar chart …")

def _m(df, c):
    try: v=col(df,c); v=v[np.isfinite(v)]; return float(np.mean(v))
    except: return np.nan

metrics_bar = {
    "Growth rate\n(h⁻¹)":           (_m(df_o,"listeners__mass__instantaneous_growth_rate")*3600,
                                      _m(df_s,"listeners__mass__instantaneous_growth_rate")*3600),
    "Active RNAP\n(×10²)":          (_m(df_o,"listeners__unique_molecule_counts__active_RNAP")/100,
                                      _m(df_s,"listeners__unique_molecule_counts__active_RNAP")/100),
    "Active ribosomes\n(×10³)":     (_m(df_o,"listeners__unique_molecule_counts__active_ribosome")/1000,
                                      _m(df_s,"listeners__unique_molecule_counts__active_ribosome")/1000),
    "rRNA mass\n(fg)":              (_m(df_o,"listeners__mass__rRna_mass"),
                                      _m(df_s,"listeners__mass__rRna_mass")),
    "mRNA mass\n(fg)":              (_m(df_o,"listeners__mass__mRna_mass"),
                                      _m(df_s,"listeners__mass__mRna_mass")),
    "σ38-TU synth\n(×10⁻⁵)":       (float(sp_rpos_o.mean())*1e5,
                                      float(sp_rpos_s.mean())*1e5),
    "rRNA synth\n(×10⁻³)":         (float(sp_rrna_o.mean())*1e3,
                                      float(sp_rrna_s.mean())*1e3),
}

fig, ax = plt.subplots(figsize=(12, 5.5))
fig.subplots_adjust(bottom=0.22, left=0.10, right=0.97, top=0.88)
fig.suptitle("Whole-Cell Model Comparison: Key Metrics",
             fontsize=14, fontweight="bold", y=0.97)

x = np.arange(len(metrics_bar))
w = 0.32
labels_bar = list(metrics_bar.keys())
vals_o = [v[0] for v in metrics_bar.values()]
vals_s = [v[1] for v in metrics_bar.values()]

ax.bar(x - w/2, vals_o, w, color=C_ORIG,  label="Original",      alpha=0.88,
       edgecolor="white", linewidth=0.4)
ax.bar(x + w/2, vals_s, w, color=C_SIGMA, label="Sigma factor",  alpha=0.88,
       edgecolor="white", linewidth=0.4)

ax.set_xticks(x)
ax.set_xticklabels(labels_bar, fontsize=10)
ax.set_ylabel("Value (see axis labels for units)", fontsize=11)
ax.legend(fontsize=10, loc="upper right")

# Annotate % change above each pair
for xi, (vo, vs) in zip(x, zip(vals_o, vals_s)):
    if vo > 0:
        pct = (vs - vo) / vo * 100
        ymax = max(vo, vs)
        sign = "+" if pct >= 0 else ""
        ax.text(xi, ymax * 1.04, f"{sign}{pct:.1f}%",
                ha="center", fontsize=9, color="black", fontweight="bold")

label(ax, "A", x=-0.05, y=1.04)
save(fig, "fig9_summary_bars")

# ── Done ──────────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print(f"All figures saved to: {OUT_DIR}/")
print(f"  9 × PNG (300 dpi) + 9 × PDF (vector)")
print("=" * 60)
