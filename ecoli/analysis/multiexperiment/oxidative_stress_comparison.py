"""
Oxidative Stress Cross-Condition Comparison
============================================
Six-panel dashboard overlaying baseline aerobic vs H2O2 challenge conditions
for direct comparison of the oxidative stress response.

Panels:
  1. H2O2 concentration (µM, log scale)
  2. OxyR oxidized fraction
  3. OxyR fold change (transcriptional response)
  4. Antioxidant enzyme fluxes — AhpCF / KatG / KatE
  5. Cumulative DNA damage (Fenton)
  6. NADPH consumed per timestep (metabolic cost)

Add to an analysis config under:
    "analysis_options": {
        "experiment_id": ["ox_stress_base_v5", "ox_stress_chal_v4"],
        "multiexperiment": {"oxidative_stress_comparison": {}}
    }

Reference:
  Imlay (2013) Ann Rev Biochem 82:145–168
  Seaver & Imlay (2001) J Bacteriol 183:7173–7181
"""

import os
from typing import Any

import altair as alt
import polars as pl
from duckdb import DuckDBPyConnection

from ecoli.library.parquet_emitter import read_stacked_columns

_OX_COLS = [
    "listeners__oxidative_stress__h2o2_uM",
    "listeners__oxidative_stress__oxyr_ox_fraction",
    "listeners__oxidative_stress__ahpcf_flux_uM_per_s",
    "listeners__oxidative_stress__katg_flux_uM_per_s",
    "listeners__oxidative_stress__kate_flux_uM_per_s",
    "listeners__oxidative_stress__total_scavenging_uM_per_s",
    "listeners__oxidative_stress__nadph_consumed",
    "listeners__oxidative_stress__cumulative_dna_damage",
    "listeners__oxidative_stress__dna_damage_rate",
    "listeners__oxidative_stress__oxyr_fold_change",
    "listeners__oxidative_stress__soxrs_fold_change",
    "time",
]

CONDITION_LABELS = {
    "ox_stress_base_v5": "Baseline (endogenous H₂O₂, 14 µM/s)",
    "ox_stress_chal_v4": "Challenge (+100 µM/s H₂O₂)",
    "ox_stress_base_v4": "Baseline (endogenous H₂O₂, 14 µM/s)",
    "ox_stress_chal_v3": "Challenge (+100 µM/s H₂O₂)",
}

CONDITION_COLORS = {
    "Baseline (endogenous H₂O₂, 14 µM/s)": "#1565C0",
    "Challenge (+100 µM/s H₂O₂)":          "#B71C1C",
}


def _load_experiment(
    exp_id: str,
    history_sql: str,
    conn: DuckDBPyConnection,
) -> pl.DataFrame:
    available = []
    for col in _OX_COLS:
        try:
            conn.execute(
                f"SELECT {col} FROM ({history_sql}) "
                f"WHERE experiment_id='{exp_id}' LIMIT 1"
            )
            available.append(col)
        except Exception:
            pass
    if not available or "time" not in available:
        return pl.DataFrame()
    exp_q = (
        f"SELECT * FROM ({history_sql}) WHERE experiment_id = '{exp_id}'"
    )
    df = pl.DataFrame(read_stacked_columns(exp_q, available, conn=conn))
    if df.is_empty():
        return pl.DataFrame()
    df = df.sort("time")
    t0 = df["time"].min()
    return df.with_columns(
        ((pl.col("time") - t0) / 60).alias("time_min")
    )


def _long_series(
    df: pl.DataFrame,
    col: str,
    label: str,
    t_col: str = "time_min",
) -> pl.DataFrame:
    return pl.DataFrame({
        "Time (min)": df[t_col].to_list(),
        "Value":      df[col].to_list(),
        "Condition":  [label] * len(df),
    })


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

    experiment_ids = [
        r[0] for r in conn.sql(
            f"SELECT DISTINCT experiment_id FROM ({config_sql})"
        ).fetchall()
    ]

    frames: dict[str, pl.DataFrame] = {}
    for exp_id in sorted(experiment_ids):
        df = _load_experiment(exp_id, history_sql, conn)
        if df.is_empty():
            print(f"oxidative_stress_comparison: no data for {exp_id}, skipping.")
            continue
        if "listeners__oxidative_stress__h2o2_uM" not in df.columns:
            print(f"oxidative_stress_comparison: no oxidative_stress listener "
                  f"for {exp_id} — is ecoli-oxidative-stress in add_processes?")
            continue
        label = CONDITION_LABELS.get(exp_id, exp_id)
        frames[label] = df

    if not frames:
        print("oxidative_stress_comparison: no usable experiments found.")
        return

    color_domain = list(frames.keys())
    color_range  = [CONDITION_COLORS.get(c, "#333333") for c in color_domain]
    color_scale  = alt.Scale(domain=color_domain, range=color_range)

    # ------------------------------------------------------------------
    # Panel 1 — H2O2 concentration (log scale)
    # ------------------------------------------------------------------
    h2o2_rows = []
    for label, df in frames.items():
        vals = [max(v, 1e-6) for v in df["listeners__oxidative_stress__h2o2_uM"].to_list()]
        h2o2_rows.append(pl.DataFrame({
            "Time (min)": df["time_min"].to_list(),
            "H₂O₂ (µM)":  vals,
            "Condition":   [label] * len(df),
        }))
    p1 = (
        alt.Chart(pl.concat(h2o2_rows))
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q", title="Time (min)"),
            y=alt.Y("H₂O₂ (µM):Q",
                    title="H₂O₂ (µM) — log scale",
                    scale=alt.Scale(type="log")),
            color=alt.Color("Condition:N", scale=color_scale),
            tooltip=["Time (min):Q", "H₂O₂ (µM):Q", "Condition:N"],
        )
        .properties(
            title="Intracellular H₂O₂ — QSS steady-state",
            width=700, height=170,
        )
    )

    # ------------------------------------------------------------------
    # Panel 2 — OxyR oxidized fraction
    # ------------------------------------------------------------------
    oxyr_rows = []
    for label, df in frames.items():
        if "listeners__oxidative_stress__oxyr_ox_fraction" in df.columns:
            oxyr_rows.append(_long_series(
                df, "listeners__oxidative_stress__oxyr_ox_fraction", label
            ))
    p2 = (
        alt.Chart(pl.concat(oxyr_rows) if oxyr_rows else pl.DataFrame())
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Value:Q", title="OxyR oxidized fraction"),
            color=alt.Color("Condition:N", scale=color_scale),
            tooltip=["Time (min):Q", "Value:Q", "Condition:N"],
        )
        .properties(
            title="OxyR Activation — fraction of OxyR in oxidized (active) form",
            width=700, height=150,
        )
    )

    # ------------------------------------------------------------------
    # Panel 3 — OxyR fold change
    # ------------------------------------------------------------------
    fc_rows = []
    for label, df in frames.items():
        if "listeners__oxidative_stress__oxyr_fold_change" in df.columns:
            fc_rows.append(_long_series(
                df, "listeners__oxidative_stress__oxyr_fold_change", label
            ))
    p3 = (
        alt.Chart(pl.concat(fc_rows) if fc_rows else pl.DataFrame())
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Value:Q", title="Fold change (× basal)"),
            color=alt.Color("Condition:N", scale=color_scale),
            tooltip=["Time (min):Q", "Value:Q", "Condition:N"],
        )
        .properties(
            title="OxyR Transcriptional Fold Change — katG, ahpC, dps, grxA upregulation",
            width=700, height=150,
        )
    )

    # ------------------------------------------------------------------
    # Panel 4 — Enzyme fluxes (AhpCF, KatG, total)
    # ------------------------------------------------------------------
    flux_rows = []
    enzyme_map = {
        "listeners__oxidative_stress__ahpcf_flux_uM_per_s": "AhpCF",
        "listeners__oxidative_stress__katg_flux_uM_per_s":  "KatG",
        "listeners__oxidative_stress__total_scavenging_uM_per_s": "Total",
    }
    for label, df in frames.items():
        for col, enz in enzyme_map.items():
            if col in df.columns:
                flux_rows.append(pl.DataFrame({
                    "Time (min)": df["time_min"].to_list(),
                    "Flux (µM/s)": df[col].to_list(),
                    "Series": [f"{enz} — {label}"] * len(df),
                    "Enzyme":     [enz] * len(df),
                    "Condition":  [label] * len(df),
                }))

    flux_df = pl.concat(flux_rows) if flux_rows else pl.DataFrame()
    enzyme_colors = ["#1565C0", "#2E7D32", "#B71C1C", "#E65100", "#000000", "#880E4F"]
    series_vals = flux_df["Series"].unique().sort().to_list() if not flux_df.is_empty() else []
    p4 = (
        alt.Chart(flux_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Flux (µM/s):Q", title="Scavenging flux (µM/s)"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=series_vals,
                    range=enzyme_colors[:len(series_vals)],
                ),
            ),
            strokeDash=alt.condition(
                alt.datum.Enzyme == "Total",
                alt.value([4, 2]),
                alt.value([0]),
            ),
            tooltip=["Time (min):Q", "Flux (µM/s):Q", "Series:N"],
        )
        .properties(
            title="Antioxidant Enzyme Fluxes — AhpCF saturates at Vmax, KatG negligible until mM H₂O₂",
            width=700, height=150,
        )
    )

    # ------------------------------------------------------------------
    # Panel 5 — Cumulative DNA damage
    # ------------------------------------------------------------------
    dna_rows = []
    for label, df in frames.items():
        if "listeners__oxidative_stress__cumulative_dna_damage" in df.columns:
            dna_rows.append(_long_series(
                df, "listeners__oxidative_stress__cumulative_dna_damage", label
            ))
    p5 = (
        alt.Chart(pl.concat(dna_rows) if dna_rows else pl.DataFrame())
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Value:Q", title="Cumulative DNA damage (events)"),
            color=alt.Color("Condition:N", scale=color_scale),
            tooltip=["Time (min):Q", "Value:Q", "Condition:N"],
        )
        .properties(
            title="Cumulative DNA Damage — Fenton: k·[H₂O₂]·[Fe²⁺], k = 0.076 µM⁻¹s⁻¹",
            width=700, height=150,
        )
    )

    # ------------------------------------------------------------------
    # Panel 6 — NADPH consumed (metabolic burden)
    # ------------------------------------------------------------------
    nadph_rows = []
    for label, df in frames.items():
        if "listeners__oxidative_stress__nadph_consumed" in df.columns:
            nadph_rows.append(_long_series(
                df, "listeners__oxidative_stress__nadph_consumed", label
            ))
    p6 = (
        alt.Chart(pl.concat(nadph_rows) if nadph_rows else pl.DataFrame())
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Value:Q", title="NADPH molecules / timestep"),
            color=alt.Color("Condition:N", scale=color_scale),
            tooltip=["Time (min):Q", "Value:Q", "Condition:N"],
        )
        .properties(
            title="NADPH Metabolic Cost — AhpCF consumes 2 NADPH per H₂O₂ reduced",
            width=700, height=150,
        )
    )

    # ------------------------------------------------------------------
    # Assemble dashboard
    # ------------------------------------------------------------------
    dashboard = alt.vconcat(p1, p2, p3, p4, p5, p6).properties(
        title=alt.TitleParams(
            text="Oxidative Stress Response — Baseline vs H₂O₂ Challenge",
            fontSize=16, fontWeight="bold",
        )
    ).configure_legend(
        orient="bottom",
        titleFontSize=11,
        labelFontSize=11,
    )

    out_path = os.path.join(outdir, "oxidative_stress_comparison.html")
    dashboard.save(out_path)
    print(f"Saved: {out_path}")

    # ------------------------------------------------------------------
    # Numeric summary table
    # ------------------------------------------------------------------
    summary_rows = []
    for label, df in frames.items():
        n = len(df)
        def _mean(col):
            return df[col].mean() if col in df.columns else float("nan")
        def _max(col):
            return df[col].max() if col in df.columns else float("nan")
        def _last(col):
            return df[col][-1] if col in df.columns else float("nan")
        summary_rows.append({
            "condition":            label,
            "H2O2_mean_uM":         _mean("listeners__oxidative_stress__h2o2_uM"),
            "H2O2_max_uM":          _max("listeners__oxidative_stress__h2o2_uM"),
            "OxyR_ox_mean":         _mean("listeners__oxidative_stress__oxyr_ox_fraction"),
            "OxyR_fc_max":          _max("listeners__oxidative_stress__oxyr_fold_change"),
            "SoxRS_fc_max":         _max("listeners__oxidative_stress__soxrs_fold_change"),
            "AhpCF_flux_mean_uM_s": _mean("listeners__oxidative_stress__ahpcf_flux_uM_per_s"),
            "KatG_flux_mean_uM_s":  _mean("listeners__oxidative_stress__katg_flux_uM_per_s"),
            "total_scav_mean_uM_s": _mean("listeners__oxidative_stress__total_scavenging_uM_per_s"),
            "DNA_damage_final":      _last("listeners__oxidative_stress__cumulative_dna_damage"),
            "NADPH_total":           df["listeners__oxidative_stress__nadph_consumed"].sum()
                                     if "listeners__oxidative_stress__nadph_consumed" in df.columns
                                     else float("nan"),
        })
    summary_df = pl.DataFrame(summary_rows)
    csv_path = os.path.join(outdir, "oxidative_stress_comparison.csv")
    summary_df.write_csv(csv_path)
    print(f"Saved: {csv_path}")
