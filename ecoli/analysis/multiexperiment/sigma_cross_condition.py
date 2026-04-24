"""
Cross-Condition Sigma Factor Competition Comparison
====================================================
Overlays ppGpp concentration, RpoD/RpoS molecule counts, and sigma holoenzyme
fractions across three experimental conditions on the same axes:

  - sigma_factor_competition   (exponential phase baseline)
  - sigma_competition_stress   (elevated ppGpp + RpoS from t=0)
  - sigma_stress_post_division (sustained stress applied after division)

Register in a combined analysis config under:
    "analysis_options": {
        "experiment_id": [
            "sigma_factor_competition",
            "sigma_competition_stress",
            "sigma_stress_post_division"
        ],
        "multiexperiment": {"sigma_cross_condition": {}}
    }

Reference: Mauri & Klumpp (2014) PLoS Comput Biol 10(10): e1003845
"""

import os
import pickle
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from duckdb import DuckDBPyConnection

from ecoli.library.parquet_emitter import read_stacked_columns
from ecoli.processes.new_transcript_initiation_toy import (
    _solve_two_sigma,
    sigma_holoenzyme_fractions,
)

# ---------------------------------------------------------------------------
# Mauri & Klumpp (2014) Table 1 parameters
# ---------------------------------------------------------------------------
N_A = 6.022e23
V = 1.32e-15          # L — average E. coli cell volume
K_E70_NM = 1.0        # nM — RpoD-core Kd
K_ES_NM = 20.0        # nM — RpoS-core Kd
K_E70_MOL = K_E70_NM * 1e-9 * N_A * V
K_ES_MOL = K_ES_NM * 1e-9 * N_A * V
ALPHA_PPGPP = 0.005   # ppGpp sensitivity on K_E70 (per µM)

# Display labels and colours per condition
CONDITION_STYLE = {
    "sigma_factor_competition": {
        "label": "Baseline (exponential)",
        "color": "#1565C0",
        "dash": [],
    },
    "sigma_competition_stress": {
        "label": "Stress from t=0",
        "color": "#B71C1C",
        "dash": [4, 2],
    },
    "sigma_stress_post_division": {
        "label": "Stress post-division",
        "color": "#E65100",
        "dash": [2, 2],
    },
    "sigma_competition_full_arrest": {
        "label": "Full arrest (ppGpp 2M)",
        "color": "#6A1B9A",
        "dash": [6, 2],
    },
}

SIGMA_COLORS = {
    "RpoD (σ70)": "#1565C0",
    "RpoS (σ38)": "#B71C1C",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_read(history_sql: str, columns: list[str],
               conn: DuckDBPyConnection) -> pl.DataFrame:
    available = []
    for col in columns:
        try:
            conn.execute(f"SELECT {col} FROM ({history_sql}) LIMIT 1")
            available.append(col)
        except Exception:
            pass
    if not available:
        return pl.DataFrame()
    return pl.DataFrame(read_stacked_columns(history_sql, available, conn=conn))


def _get_bulk_indices(sim_data_path: str) -> dict[str, int]:
    with open(sim_data_path, "rb") as f:
        sd = pickle.load(f)
    ids = list(sd.internal_state.bulk_molecules.bulk_data.fullArray()["id"])
    mols = [
        "RPOD-MONOMER[c]",
        "RPOS-MONOMER[c]",
        "APORNAP-CPLX[c]",
        "GUANOSINE-5DP-3DP[c]",
    ]
    return {m: ids.index(m) for m in mols if m in ids}


def _compute_sigma_timeseries(
    bulk_rows: list,
    time_s: list[float],
    idx: dict[str, int],
) -> dict:
    """Return per-timestep sigma competition metrics for one condition."""
    rpod_i = idx.get("RPOD-MONOMER[c]")
    rpos_i = idx.get("RPOS-MONOMER[c]")
    rnap_i = idx.get("APORNAP-CPLX[c]")
    ppgpp_i = idx.get("GUANOSINE-5DP-3DP[c]")

    t0 = min(time_s)
    time_min = [(t - t0) / 60.0 for t in time_s]

    rpod_c, rpos_c, rnap_c, ppgpp_uM = [], [], [], []
    f70_list, fS_list = [], []
    Es70_list, EsS_list = [], []

    for row in bulk_rows:
        E = float(row[rnap_i]) if rnap_i is not None else 4244.0
        s70 = float(row[rpod_i]) if rpod_i is not None else 5700.0
        sS = float(row[rpos_i]) if rpos_i is not None else 0.0
        pp_mol = float(row[ppgpp_i]) if ppgpp_i is not None else 0.0
        pp_uM = pp_mol / (N_A * V) * 1e6

        # ppGpp modulates effective K_E70 (Jishage 2002 / Mauri & Klumpp Eq. 2)
        K70_eff = K_E70_MOL * np.exp(ALPHA_PPGPP * pp_uM)
        Es70, EsS = _solve_two_sigma(E, s70, sS, K70_eff, K_ES_MOL)
        total = Es70 + EsS
        f70 = Es70 / total if total > 0 else 1.0
        fS = EsS / total if total > 0 else 0.0

        rpod_c.append(s70)
        rpos_c.append(sS)
        rnap_c.append(E)
        ppgpp_uM.append(pp_uM)
        f70_list.append(f70)
        fS_list.append(fS)
        Es70_list.append(Es70)
        EsS_list.append(EsS)

    return {
        "time_min": time_min,
        "ppgpp_uM": ppgpp_uM,
        "rpod_count": rpod_c,
        "rpos_count": rpos_c,
        "rnap_count": rnap_c,
        "f_rpod": f70_list,
        "f_rpos": fS_list,
        "Es70": Es70_list,
        "EsS": EsS_list,
    }


# ---------------------------------------------------------------------------
# Main plot function
# ---------------------------------------------------------------------------

def plot(
    params: dict[str, Any],
    conn: DuckDBPyConnection,
    history_sql: str,
    config_sql: str,
    success_sql: str,
    sim_data_paths: dict[str, dict[int, str]],
    validation_data_paths: list[str],
    outdir: str,
    variant_metadata: dict[str, dict[int, Any]],
    variant_names: dict[str, str],
):
    os.makedirs(outdir, exist_ok=True)

    # ------------------------------------------------------------------
    # Resolve sim_data path (use first variant of first experiment)
    # ------------------------------------------------------------------
    sim_data_path = None
    for exp_paths in sim_data_paths.values():
        for path in exp_paths.values():
            sim_data_path = path
            break
        if sim_data_path:
            break

    if sim_data_path is None:
        print("sigma_cross_condition: no sim_data_path found, skipping.")
        return

    idx = _get_bulk_indices(sim_data_path)

    # ------------------------------------------------------------------
    # Load bulk + time for all experiments at once
    # ------------------------------------------------------------------
    bulk_df = _safe_read(history_sql, ["bulk", "time", "experiment_id"], conn)
    if bulk_df.is_empty() or "bulk" not in bulk_df.columns:
        print("sigma_cross_condition: bulk column not found.")
        return

    # ------------------------------------------------------------------
    # Per-condition timeseries computation
    # ------------------------------------------------------------------
    all_rows: list[dict] = []   # for combined long-form DataFrames
    csv_frames: list[pl.DataFrame] = []

    experiment_ids = bulk_df["experiment_id"].unique().to_list()

    for exp_id in sorted(experiment_ids):
        style = CONDITION_STYLE.get(
            exp_id,
            {"label": exp_id, "color": "#555555", "dash": []},
        )
        cond_df = bulk_df.filter(pl.col("experiment_id") == exp_id).sort("time")
        bulk_rows = cond_df["bulk"].to_list()
        time_s = cond_df["time"].to_list()

        ts = _compute_sigma_timeseries(bulk_rows, time_s, idx)
        n = len(ts["time_min"])
        label = style["label"]

        for i in range(n):
            all_rows.append({
                "Time (min)":       ts["time_min"][i],
                "ppGpp (µM)":       ts["ppgpp_uM"][i],
                "RpoD (molecules)": ts["rpod_count"][i],
                "RpoS (molecules)": ts["rpos_count"][i],
                "f_RpoD":           ts["f_rpod"][i],
                "f_RpoS":           ts["f_rpos"][i],
                "Es70 (molecules)": ts["Es70"][i],
                "EsS (molecules)":  ts["EsS"][i],
                "Condition":        label,
                "experiment_id":    exp_id,
            })

        csv_frames.append(pl.DataFrame({
            "experiment_id": [exp_id] * n,
            "condition":     [label] * n,
            "time_min":      ts["time_min"],
            "ppgpp_uM":      ts["ppgpp_uM"],
            "rpod_count":    ts["rpod_count"],
            "rpos_count":    ts["rpos_count"],
            "f_rpod":        ts["f_rpod"],
            "f_rpos":        ts["f_rpos"],
            "Es70":          ts["Es70"],
            "EsS":           ts["EsS"],
        }))

    long_df = pl.DataFrame(all_rows)

    # Condition colour scale (only for conditions present in data)
    present_labels = long_df["Condition"].unique().to_list()
    cond_domain = [
        CONDITION_STYLE[eid]["label"]
        for eid in sorted(CONDITION_STYLE)
        if CONDITION_STYLE[eid]["label"] in present_labels
    ] + [
        lbl for lbl in present_labels
        if lbl not in [CONDITION_STYLE[e]["label"] for e in CONDITION_STYLE]
    ]
    cond_range = [
        CONDITION_STYLE[eid]["color"]
        for eid in sorted(CONDITION_STYLE)
        if CONDITION_STYLE[eid]["label"] in present_labels
    ] + ["#555555"] * max(0, len(present_labels) - len(CONDITION_STYLE))

    cond_scale = alt.Scale(domain=cond_domain, range=cond_range)
    cond_color = alt.Color("Condition:N", scale=cond_scale, title="Condition")

    # ------------------------------------------------------------------
    # Panel 1 — ppGpp concentration
    # ------------------------------------------------------------------
    p1 = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q", title="Time (min)"),
            y=alt.Y("ppGpp (µM):Q", title="ppGpp (µM)"),
            color=cond_color,
            tooltip=["Condition:N", "Time (min):Q", "ppGpp (µM):Q"],
        )
        .properties(
            title="ppGpp Concentration — stringent response alarmone",
            width=680, height=180,
        )
    )

    # ------------------------------------------------------------------
    # Panel 2 — RpoD and RpoS molecule counts (two sub-panels)
    # ------------------------------------------------------------------
    sigma_counts_df = pl.concat([
        long_df.select([
            pl.col("Time (min)"),
            pl.col("RpoD (molecules)").alias("Molecules"),
            pl.lit("RpoD (σ70)").alias("Sigma factor"),
            pl.col("Condition"),
        ]),
        long_df.select([
            pl.col("Time (min)"),
            pl.col("RpoS (molecules)").alias("Molecules"),
            pl.lit("RpoS (σ38)").alias("Sigma factor"),
            pl.col("Condition"),
        ]),
    ])

    p2 = (
        alt.Chart(sigma_counts_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Molecules:Q", title="Sigma factor molecules"),
            color=cond_color,
            strokeDash=alt.StrokeDash(
                "Sigma factor:N",
                scale=alt.Scale(
                    domain=["RpoD (σ70)", "RpoS (σ38)"],
                    range=[[1, 0], [4, 2]],
                ),
                legend=alt.Legend(title="Sigma factor"),
            ),
            tooltip=["Condition:N", "Sigma factor:N", "Time (min):Q", "Molecules:Q"],
        )
        .properties(
            title="RpoD (solid) and RpoS (dashed) Molecule Counts",
            width=680, height=200,
        )
    )

    # ------------------------------------------------------------------
    # Panel 3 — Sigma holoenzyme fractions (the key competition panel)
    # ------------------------------------------------------------------
    frac_df = pl.concat([
        long_df.select([
            pl.col("Time (min)"),
            pl.col("f_RpoD").alias("Fraction"),
            pl.lit("RpoD (σ70)").alias("Sigma factor"),
            pl.col("Condition"),
        ]),
        long_df.select([
            pl.col("Time (min)"),
            pl.col("f_RpoS").alias("Fraction"),
            pl.lit("RpoS (σ38)").alias("Sigma factor"),
            pl.col("Condition"),
        ]),
    ])

    p3 = (
        alt.Chart(frac_df)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y(
                "Fraction:Q",
                title="Holoenzyme fraction",
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=cond_color,
            strokeDash=alt.StrokeDash(
                "Sigma factor:N",
                scale=alt.Scale(
                    domain=["RpoD (σ70)", "RpoS (σ38)"],
                    range=[[1, 0], [4, 2]],
                ),
                legend=alt.Legend(title="Sigma factor"),
            ),
            tooltip=["Condition:N", "Sigma factor:N", "Time (min):Q", "Fraction:Q"],
        )
        .properties(
            title=(
                "Sigma Holoenzyme Fractions — Mauri & Klumpp (2014) Eq. 3-8 "
                f"[K_E70={K_E70_NM} nM, K_ES={K_ES_NM} nM, ppGpp modulation α={ALPHA_PPGPP}]"
            ),
            width=680, height=220,
        )
    )

    # ------------------------------------------------------------------
    # Panel 4 — Holoenzyme molecule counts (E·σ70 and E·σS)
    # ------------------------------------------------------------------
    holo_df = pl.concat([
        long_df.select([
            pl.col("Time (min)"),
            pl.col("Es70 (molecules)").alias("Molecules"),
            pl.lit("E·σ70").alias("Holoenzyme"),
            pl.col("Condition"),
        ]),
        long_df.select([
            pl.col("Time (min)"),
            pl.col("EsS (molecules)").alias("Molecules"),
            pl.lit("E·σS").alias("Holoenzyme"),
            pl.col("Condition"),
        ]),
    ])

    p4 = (
        alt.Chart(holo_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Molecules:Q", title="Holoenzyme molecules"),
            color=cond_color,
            strokeDash=alt.StrokeDash(
                "Holoenzyme:N",
                scale=alt.Scale(
                    domain=["E·σ70", "E·σS"],
                    range=[[1, 0], [4, 2]],
                ),
                legend=alt.Legend(title="Holoenzyme"),
            ),
            tooltip=["Condition:N", "Holoenzyme:N", "Time (min):Q", "Molecules:Q"],
        )
        .properties(
            title="Holoenzyme Molecule Counts (E·σ70 solid, E·σS dashed)",
            width=680, height=180,
        )
    )

    # ------------------------------------------------------------------
    # Panel 5 — Phase portrait: RpoS count vs f_RpoS, coloured by condition
    # ------------------------------------------------------------------
    p5 = (
        alt.Chart(long_df)
        .mark_circle(size=18, opacity=0.65)
        .encode(
            x=alt.X("RpoS (molecules):Q", title="RpoS molecules"),
            y=alt.Y(
                "f_RpoS:Q",
                title="RpoS holoenzyme fraction",
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=cond_color,
            tooltip=["Condition:N", "Time (min):Q",
                     "RpoS (molecules):Q", "f_RpoS:Q", "ppGpp (µM):Q"],
        )
        .properties(
            title="Phase Portrait: RpoS abundance vs holoenzyme fraction",
            width=680, height=260,
        )
    )

    # ------------------------------------------------------------------
    # Panel 6 — ppGpp vs f_RpoS scatter (shows the switching curve)
    # ------------------------------------------------------------------
    p6 = (
        alt.Chart(long_df)
        .mark_circle(size=18, opacity=0.65)
        .encode(
            x=alt.X("ppGpp (µM):Q", title="ppGpp (µM)"),
            y=alt.Y(
                "f_RpoS:Q",
                title="RpoS holoenzyme fraction",
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=cond_color,
            tooltip=["Condition:N", "Time (min):Q", "ppGpp (µM):Q", "f_RpoS:Q"],
        )
        .properties(
            title="ppGpp Elevation → σ70→σS Switch (all conditions overlaid)",
            width=680, height=260,
        )
    )

    # ------------------------------------------------------------------
    # Assemble dashboard
    # ------------------------------------------------------------------
    dashboard = alt.vconcat(p1, p2, p3, p4, p5, p6).properties(
        title=alt.TitleParams(
            "Cross-Condition Sigma Factor Competition: "
            "Baseline vs Stress vs Post-Division Stress",
            fontSize=15,
            anchor="middle",
        )
    ).resolve_legend(color="shared", strokeDash="independent")

    out_html = os.path.join(outdir, "sigma_cross_condition.html")
    dashboard.save(out_html)
    print(f"sigma_cross_condition: saved dashboard → {out_html}")

    # ------------------------------------------------------------------
    # Save combined CSV
    # ------------------------------------------------------------------
    if csv_frames:
        combined_csv = pl.concat(csv_frames)
        out_csv = os.path.join(outdir, "sigma_cross_condition.csv")
        combined_csv.write_csv(out_csv)
        print(f"sigma_cross_condition: saved data → {out_csv}")
