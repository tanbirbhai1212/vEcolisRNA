"""
ppGpp Concentration Over Time
==============================
Plots intracellular ppGpp concentration in µM using cell volume to convert
molecule counts from the bulk array.

Add to any config under:
    "analysis_options": {"single": {"ppGpp": {}}}
"""

import os
import pickle
from typing import Any

import altair as alt
import polars as pl
from duckdb import DuckDBPyConnection

from ecoli.library.parquet_emitter import num_cells, read_stacked_columns

N_A = 6.022e23
V   = 1.32e-15  # L — average E. coli cell volume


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
    assert num_cells(conn, config_sql) == 1, "ppGpp plot requires single-cell data."
    os.makedirs(outdir, exist_ok=True)

    # Resolve sim_data to get bulk molecule index for ppGpp
    sim_data_path = None
    for exp_paths in sim_data_paths.values():
        for path in exp_paths.values():
            sim_data_path = path
            break
        if sim_data_path:
            break

    if sim_data_path is None:
        print("ppGpp: no sim_data_path found, skipping.")
        return

    with open(sim_data_path, "rb") as f:
        sd = pickle.load(f)
    bulk_ids = list(sd.internal_state.bulk_molecules.bulk_data.fullArray()["id"])
    try:
        ppgpp_idx = bulk_ids.index("GUANOSINE-5DP-3DP[c]")
    except ValueError:
        print("ppGpp: GUANOSINE-5DP-3DP[c] not found in bulk, skipping.")
        return

    # Read bulk + time
    df = pl.DataFrame(
        read_stacked_columns(history_sql, ["bulk", "time"], conn=conn)
    )
    if df.is_empty():
        print("ppGpp: no data found.")
        return

    time_min = ((df["time"] - df["time"].min()) / 60).to_list()
    ppgpp_uM = [
        float(row[ppgpp_idx]) / (N_A * V) * 1e6
        for row in df["bulk"].to_list()
    ]

    plot_df = pl.DataFrame({
        "Time (min)":          time_min,
        "ppGpp concentration (µM)": ppgpp_uM,
    })

    chart = (
        alt.Chart(plot_df)
        .mark_line(color="#E65100", strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q", title="Time (min)"),
            y=alt.Y(
                "ppGpp concentration (µM):Q",
                title="ppGpp concentration (µM)",
                scale=alt.Scale(domainMin=0),
            ),
            tooltip=["Time (min):Q", "ppGpp concentration (µM):Q"],
        )
        .properties(
            title="ppGpp Concentration Over Time (stringent response alarmone)",
            width=700,
            height=350,
        )
        .configure_axis(grid=True)
        .configure_view(strokeWidth=0)
    )

    out_path = os.path.join(outdir, "ppGpp.html")
    chart.save(out_path)

    plot_df.write_csv(os.path.join(outdir, "ppGpp.csv"))
    print(f"ppGpp: saved → {out_path}")
