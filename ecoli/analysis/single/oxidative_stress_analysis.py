"""
Oxidative Stress Response Analysis
====================================
Six-panel dashboard for whole-cell simulations with ecoli-oxidative-stress:

  1. H2O2 concentration (µM, log scale) — QSS steady-state vs time
  2. OxyR oxidized fraction + fold change — activation dynamics
  3. Enzyme scavenging fluxes — AhpCF, KatG, KatE, total (µM/s)
  4. SoxRS fold change — superoxide/redox sensing
  5. DNA damage rate + cumulative damage — Fenton chemistry
  6. NADPH cost — metabolic burden of antioxidant defense

Add to any config under:
    "analysis_options": {"single": {"oxidative_stress_analysis": {}}}

Reference:
  Imlay (2013) Ann Rev Biochem 82:145–168
  Mauri & Klumpp (2014) PLoS Comput Biol 10(10): e1003845
"""

import os
from typing import Any

import altair as alt
import polars as pl
from duckdb import DuckDBPyConnection

from ecoli.library.parquet_emitter import num_cells, read_stacked_columns

# Listener column names emitted by OxidativeStress process
_COLS = [
    "listeners__oxidative_stress__h2o2_uM",
    "listeners__oxidative_stress__oxyr_ox_fraction",
    "listeners__oxidative_stress__soxr_ox_fraction",
    "listeners__oxidative_stress__ahpcf_flux_uM_per_s",
    "listeners__oxidative_stress__katg_flux_uM_per_s",
    "listeners__oxidative_stress__kate_flux_uM_per_s",
    "listeners__oxidative_stress__total_scavenging_uM_per_s",
    "listeners__oxidative_stress__nadph_consumed",
    "listeners__oxidative_stress__dna_damage_rate",
    "listeners__oxidative_stress__cumulative_dna_damage",
    "listeners__oxidative_stress__oxyr_fold_change",
    "listeners__oxidative_stress__soxrs_fold_change",
    "time",
]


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
    assert num_cells(conn, config_sql) == 1, (
        "oxidative_stress_analysis requires single-cell data."
    )
    os.makedirs(outdir, exist_ok=True)

    df = _safe_read(history_sql, _COLS, conn)
    if df.is_empty() or "listeners__oxidative_stress__h2o2_uM" not in df.columns:
        print("oxidative_stress_analysis: oxidative_stress listener not found — "
              "is ecoli-oxidative-stress in add_processes?")
        return

    df = df.sort("time")
    t0 = df["time"].min()
    t_min = ((df["time"] - t0) / 60).to_list()
    n = len(t_min)

    h2o2       = df["listeners__oxidative_stress__h2o2_uM"].to_list()
    oxyr_ox    = df["listeners__oxidative_stress__oxyr_ox_fraction"].to_list()
    soxr_ox    = df["listeners__oxidative_stress__soxr_ox_fraction"].to_list()
    ahpcf_flux = df["listeners__oxidative_stress__ahpcf_flux_uM_per_s"].to_list()
    katg_flux  = df["listeners__oxidative_stress__katg_flux_uM_per_s"].to_list()
    kate_flux  = df["listeners__oxidative_stress__kate_flux_uM_per_s"].to_list()
    total_sc   = df["listeners__oxidative_stress__total_scavenging_uM_per_s"].to_list()
    nadph      = df["listeners__oxidative_stress__nadph_consumed"].to_list()
    dna_rate   = df["listeners__oxidative_stress__dna_damage_rate"].to_list()
    dna_cum    = df["listeners__oxidative_stress__cumulative_dna_damage"].to_list()
    oxyr_fc    = df["listeners__oxidative_stress__oxyr_fold_change"].to_list()
    soxrs_fc   = df["listeners__oxidative_stress__soxrs_fold_change"].to_list()

    # ------------------------------------------------------------------
    # Panel 1 — H2O2 concentration (µM)
    # ------------------------------------------------------------------
    h2o2_safe = [max(h, 1e-6) for h in h2o2]   # avoid log(0)
    p1 = (
        alt.Chart(pl.DataFrame({"Time (min)": t_min, "H₂O₂ (µM)": h2o2_safe}))
        .mark_line(color="#C62828", strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("H₂O₂ (µM):Q",
                    title="H₂O₂ (µM)",
                    scale=alt.Scale(type="log")),
            tooltip=["Time (min):Q", "H₂O₂ (µM):Q"],
        )
        .properties(
            title="Intracellular H₂O₂ — QSS concentration",
            width=700, height=160,
        )
    )

    # ------------------------------------------------------------------
    # Panel 2 — OxyR oxidized fraction + fold change
    # ------------------------------------------------------------------
    oxyr_df = pl.DataFrame({
        "Time (min)": t_min * 2,
        "Value":      oxyr_ox + oxyr_fc,
        "Metric":     ["OxyR oxidized fraction"] * n + ["OxyR fold change (AU)"] * n,
    })
    p2 = (
        alt.Chart(oxyr_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Value:Q", title="OxyR activity"),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=["OxyR oxidized fraction", "OxyR fold change (AU)"],
                    range=["#E65100", "#BF360C"],
                ),
            ),
            tooltip=["Time (min):Q", "Value:Q", "Metric:N"],
        )
        .properties(
            title="OxyR Activation — oxidized fraction & transcriptional fold change",
            width=700, height=160,
        )
    )

    # ------------------------------------------------------------------
    # Panel 3 — Enzyme scavenging fluxes
    # ------------------------------------------------------------------
    flux_labels = (
        ["AhpCF"] * n + ["KatG"] * n + ["KatE"] * n + ["Total"] * n
    )
    flux_vals = ahpcf_flux + katg_flux + kate_flux + total_sc
    flux_colors = ["#1565C0", "#2E7D32", "#6A1B9A", "#000000"]
    flux_df = pl.DataFrame({
        "Time (min)": t_min * 4,
        "Flux (µM/s)": flux_vals,
        "Enzyme": flux_labels,
    })
    p3 = (
        alt.Chart(flux_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Flux (µM/s):Q", title="Scavenging flux (µM/s)"),
            color=alt.Color(
                "Enzyme:N",
                scale=alt.Scale(
                    domain=["AhpCF", "KatG", "KatE", "Total"],
                    range=flux_colors,
                ),
            ),
            strokeDash=alt.condition(
                alt.datum.Enzyme == "Total",
                alt.value([4, 2]),
                alt.value([0]),
            ),
            tooltip=["Time (min):Q", "Flux (µM/s):Q", "Enzyme:N"],
        )
        .properties(
            title="Antioxidant Enzyme Fluxes — AhpCF / KatG / KatE",
            width=700, height=160,
        )
    )

    # ------------------------------------------------------------------
    # Panel 4 — SoxRS fold change
    # ------------------------------------------------------------------
    p4 = (
        alt.Chart(pl.DataFrame({"Time (min)": t_min, "SoxRS FC": soxrs_fc}))
        .mark_line(color="#4527A0", strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("SoxRS FC:Q", title="SoxRS fold change"),
            tooltip=["Time (min):Q", "SoxRS FC:Q"],
        )
        .properties(
            title="SoxRS Activation — superoxide / redox stress sensor",
            width=700, height=130,
        )
    )

    # ------------------------------------------------------------------
    # Panel 5 — DNA damage (Fenton)
    # ------------------------------------------------------------------
    dna_df = pl.DataFrame({
        "Time (min)": t_min * 2,
        "Value":      dna_rate + dna_cum,
        "Metric":     ["Damage rate (events/s)"] * n + ["Cumulative damage"] * n,
    })
    p5 = (
        alt.Chart(dna_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Value:Q", title="DNA damage"),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=["Damage rate (events/s)", "Cumulative damage"],
                    range=["#B71C1C", "#880E4F"],
                ),
            ),
            tooltip=["Time (min):Q", "Value:Q", "Metric:N"],
        )
        .properties(
            title="DNA Damage — Fenton chemistry (k·[H₂O₂]·[Fe²⁺])",
            width=700, height=130,
        )
    )

    # ------------------------------------------------------------------
    # Panel 6 — NADPH consumed (metabolic cost)
    # ------------------------------------------------------------------
    p6 = (
        alt.Chart(pl.DataFrame({"Time (min)": t_min, "NADPH consumed": nadph}))
        .mark_area(color="#00695C", opacity=0.5, line={"color": "#00695C"})
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("NADPH consumed:Q", title="NADPH molecules/step"),
            tooltip=["Time (min):Q", "NADPH consumed:Q"],
        )
        .properties(
            title="NADPH Consumed — metabolic cost of AhpCF reduction",
            width=700, height=130,
        )
    )

    # ------------------------------------------------------------------
    # Combine & save
    # ------------------------------------------------------------------
    dashboard = alt.vconcat(p1, p2, p3, p4, p5, p6).properties(
        title=alt.TitleParams(
            text="Oxidative Stress Response — Whole-Cell Model",
            fontSize=16, fontWeight="bold",
        )
    )

    out_path = os.path.join(outdir, "oxidative_stress_analysis.html")
    dashboard.save(out_path)
    print(f"Saved: {out_path}")

    # Also save numeric summary as CSV
    summary = pl.DataFrame({
        "metric": [
            "H2O2_mean_uM", "H2O2_max_uM",
            "OxyR_ox_mean", "OxyR_fc_max",
            "SoxRS_fc_max",
            "AhpCF_flux_mean_uM_s", "total_scavenge_mean_uM_s",
            "DNA_damage_final",
            "NADPH_total",
        ],
        "value": [
            sum(h2o2) / n, max(h2o2),
            sum(oxyr_ox) / n, max(oxyr_fc),
            max(soxrs_fc),
            sum(ahpcf_flux) / n, sum(total_sc) / n,
            dna_cum[-1] if dna_cum else 0.0,
            sum(nadph),
        ],
    })
    csv_path = os.path.join(outdir, "oxidative_stress_summary.csv")
    summary.write_csv(csv_path)
    print(f"Saved: {csv_path}")
