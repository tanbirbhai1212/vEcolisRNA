"""
rRNA Dynamics Cross-Condition Comparison
=========================================
Overlays 16S and 23S rRNA molecule counts on a log10 y-axis (raw counts,
no normalization) for baseline vs stress conditions.

Add to a combined analysis config under:
    "analysis_options": {
        "experiment_id": ["sigma_factor_competition", "sigma_competition_stress"],
        "multiexperiment": {"rrna_comparison": {}}
    }
"""

import os
from typing import Any

import altair as alt
import polars as pl
from duckdb import DuckDBPyConnection

from ecoli.library.parquet_emitter import read_stacked_columns
from ecoli.analysis.single.rrna_dynamics import _get_rrna_local_indices, _extract_timeseries

CONDITION_LABELS = {
    "sigma_factor_competition":      "Baseline (no stress)",
    "sigma_competition_stress":      "Stress (elevated ppGpp/RpoS)",
    "sigma_stress_post_division":    "Stress post-division",
    "sigma_competition_full_arrest": "Full arrest (ppGpp 2M)",
}

CONDITION_COLORS = {
    "Baseline (no stress)":          "#1565C0",
    "Stress (elevated ppGpp/RpoS)":  "#B71C1C",
    "Stress post-division":          "#E65100",
    "Full arrest (ppGpp 2M)":        "#6A1B9A",
}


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

    all_16s, all_23s = [], []

    experiment_ids = [
        r[0] for r in conn.sql(
            f"SELECT DISTINCT experiment_id FROM ({config_sql})"
        ).fetchall()
    ]

    for exp_id in sorted(experiment_ids):
        sim_data_path = None
        for path in sim_data_paths.get(exp_id, {}).values():
            sim_data_path = path
            break
        if sim_data_path is None:
            print(f"rrna_comparison: no sim_data for {exp_id}, skipping.")
            continue

        local_indices = _get_rrna_local_indices(sim_data_path)
        label = CONDITION_LABELS.get(exp_id, exp_id)
        exp_history = f"SELECT * FROM ({history_sql}) WHERE experiment_id = '{exp_id}'"
        data = _extract_timeseries(exp_history, conn, local_indices, label)

        if "16S" in data and not data["16S"].is_empty():
            all_16s.append(data["16S"])
        if "23S" in data and not data["23S"].is_empty():
            all_23s.append(data["23S"])

    if not all_16s and not all_23s:
        print("rrna_comparison: no data found.")
        return

    present_labels = sorted({
        lbl
        for df in (all_16s + all_23s)
        for lbl in df["Condition"].unique().to_list()
    })
    cond_domain = present_labels
    cond_range  = [CONDITION_COLORS.get(l, "#555555") for l in present_labels]

    def _panel(frames: list[pl.DataFrame], title: str) -> alt.Chart:
        df = pl.concat(frames)
        return (
            alt.Chart(df)
            .mark_line(strokeWidth=1.5, opacity=0.85)
            .encode(
                x=alt.X("Time (min):Q", title="Time (min)"),
                y=alt.Y(
                    "log10(Count + 1):Q",
                    title="log₁₀(Partial rRNA count + 1)",
                    scale=alt.Scale(domainMin=0),
                ),
                color=alt.Color(
                    "Condition:N",
                    scale=alt.Scale(domain=cond_domain, range=cond_range),
                    legend=alt.Legend(title="Condition"),
                ),
                detail="Molecule:N",
                tooltip=["Condition:N", "Molecule:N", "Time (min):Q",
                         "Count:Q", "log10(Count + 1):Q"],
            )
            .properties(title=title, width=580, height=320)
        )

    panels = []
    if all_16s:
        panels.append(_panel(all_16s,
            "16s rRNA Molecule Dynamics (log₁₀ scale, raw counts)"))
    if all_23s:
        panels.append(_panel(all_23s,
            "23s rRNA Molecule Dynamics (log₁₀ scale, raw counts)"))

    chart = (
        alt.hconcat(*panels).resolve_scale(color="shared")
        if len(panels) == 2 else panels[0]
    )

    out_path = os.path.join(outdir, "rrna_comparison.html")
    chart.save(out_path)
    print(f"rrna_comparison: saved → {out_path}")

    pl.concat(all_16s + all_23s).write_csv(
        os.path.join(outdir, "rrna_comparison.csv"))
