"""
rRNA Molecule Dynamics
=======================
Plots individual 16S and 23S rRNA molecule counts (from partial_rRNA_cistron_counts)
on a log10 y-axis — raw counts, no normalization.

Add to any config under:
    "analysis_options": {"single": {"rrna_dynamics": {}}}
"""

import os
import pickle
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from duckdb import DuckDBPyConnection

from ecoli.library.parquet_emitter import num_cells, read_stacked_columns


def _get_rrna_local_indices(sim_data_path: str) -> dict[str, list[tuple[int, str]]]:
    with open(sim_data_path, "rb") as f:
        sd = pickle.load(f)
    cistron_data = sd.process.transcription.cistron_data.fullArray()
    is_rrna = cistron_data["is_rRNA"]
    is_16s  = cistron_data["is_16S_rRNA"]
    is_23s  = cistron_data["is_23S_rRNA"]
    is_5s   = cistron_data["is_5S_rRNA"]
    rrna_global = [i for i, v in enumerate(is_rrna) if v]
    return {
        "16S": [(li, str(cistron_data["id"][g])) for li, g in enumerate(rrna_global) if is_16s[g]],
        "23S": [(li, str(cistron_data["id"][g])) for li, g in enumerate(rrna_global) if is_23s[g]],
        "5S":  [(li, str(cistron_data["id"][g])) for li, g in enumerate(rrna_global) if is_5s[g]],
    }


def _extract_timeseries(
    history_sql: str,
    conn: DuckDBPyConnection,
    local_indices: dict[str, list[tuple[int, str]]],
    condition_label: str,
) -> dict[str, pl.DataFrame]:
    """Returns long-form DataFrames with raw counts and log10 counts."""
    df = pl.DataFrame(
        read_stacked_columns(
            history_sql,
            ["listeners__rna_counts__partial_rRNA_cistron_counts", "time"],
            conn=conn,
        )
    )
    if df.is_empty():
        return {}

    time_min = ((df["time"] - df["time"].min()) / 60).to_list()
    counts_col = df["listeners__rna_counts__partial_rRNA_cistron_counts"].to_list()

    result = {}
    for cls in ("16S", "23S"):
        rows = []
        for local_i, mol_id in local_indices[cls]:
            counts = np.array([float(row[local_i]) for row in counts_col])
            # log10(count + 1) to handle zeros
            log_counts = np.log10(counts + 1)
            for t, c, lc in zip(time_min, counts, log_counts):
                rows.append({
                    "Time (min)":       t,
                    "Count":            c,
                    "log10(Count + 1)": lc,
                    "Molecule":         mol_id,
                    "Condition":        condition_label,
                })
        result[cls] = pl.DataFrame(rows)
    return result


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
    assert num_cells(conn, config_sql) == 1, "rrna_dynamics requires single-cell data."
    os.makedirs(outdir, exist_ok=True)

    sim_data_path = None
    for exp_paths in sim_data_paths.values():
        for path in exp_paths.values():
            sim_data_path = path
            break
        if sim_data_path:
            break

    if sim_data_path is None:
        print("rrna_dynamics: no sim_data_path found, skipping.")
        return

    local_indices = _get_rrna_local_indices(sim_data_path)

    try:
        exp_id = conn.sql(
            f"SELECT DISTINCT experiment_id FROM ({config_sql}) LIMIT 1"
        ).fetchone()[0]
    except Exception:
        exp_id = "simulation"

    data = _extract_timeseries(history_sql, conn, local_indices, exp_id)
    if not data:
        print("rrna_dynamics: no data extracted.")
        return

    _save_panels(data, outdir)


def _save_panels(data: dict[str, pl.DataFrame], outdir: str):

    def _panel(df: pl.DataFrame, title: str) -> alt.Chart:
        has_multi_condition = df["Condition"].n_unique() > 1
        encode = dict(
            x=alt.X("Time (min):Q", title="Time (min)"),
            y=alt.Y(
                "log10(Count + 1):Q",
                title="log₁₀(Partial rRNA count + 1)",
                scale=alt.Scale(domainMin=0),
            ),
            color=alt.Color(
                "Molecule:N",
                scale=alt.Scale(scheme="reds"),
                legend=alt.Legend(title=None, orient="right"),
            ),
            tooltip=["Condition:N", "Molecule:N", "Time (min):Q",
                     "Count:Q", "log10(Count + 1):Q"],
        )
        if has_multi_condition:
            encode["strokeDash"] = alt.StrokeDash(
                "Condition:N",
                scale=alt.Scale(
                    domain=df["Condition"].unique().sort().to_list(),
                    range=[[1, 0], [6, 3]],
                ),
                legend=alt.Legend(title="Condition"),
            )
        return (
            alt.Chart(df)
            .mark_line(strokeWidth=1.5)
            .encode(**encode)
            .properties(title=title, width=550, height=300)
        )

    panels = []
    if "16S" in data and not data["16S"].is_empty():
        panels.append(_panel(data["16S"],
            "16s rRNA Molecule Dynamics (log₁₀ scale, raw counts)"))
    if "23S" in data and not data["23S"].is_empty():
        panels.append(_panel(data["23S"],
            "23s rRNA Molecule Dynamics (log₁₀ scale, raw counts)"))

    if not panels:
        return

    chart = (
        alt.hconcat(*panels).resolve_scale(color="independent")
        if len(panels) == 2 else panels[0]
    )
    out_path = os.path.join(outdir, "rrna_dynamics.html")
    chart.save(out_path)
    print(f"rrna_dynamics: saved → {out_path}")

    pl.concat(list(data.values())).write_csv(
        os.path.join(outdir, "rrna_dynamics.csv"))
