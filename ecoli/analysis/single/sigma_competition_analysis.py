"""
Sigma Factor Competition Analysis
==================================
Reads whole-cell simulation output and plots:

1. RNA synthesis probability shift — RpoD vs RpoS-dependent genes
2. RNAP initiation events over time by RNA class (mRNA / tRNA / rRNA)
3. Sigma holoenzyme fractions [f_RpoD, f_RpoS] derived from bulk counts
4. Total RNAP initiations over time

Add to configs/sigma_competition.json under analysis_options:
    "single": {"sigma_competition_analysis": {}}

Reference: Mauri & Klumpp (2014) PLoS Comput Biol 10(10): e1003845
"""

import os
from typing import Any

import altair as alt
import polars as pl
import numpy as np
from duckdb import DuckDBPyConnection

from ecoli.library.parquet_emitter import num_cells, read_stacked_columns
from ecoli.processes.new_transcript_initiation_toy import (
    sigma_holoenzyme_fractions,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_read(history_sql: str, columns: list[str],
               conn: DuckDBPyConnection) -> pl.DataFrame:
    """Read columns that exist; skip missing ones silently."""
    available = []
    for col in columns:
        try:
            conn.execute(
                f"SELECT {col} FROM ({history_sql}) LIMIT 1"
            )
            available.append(col)
        except Exception:
            pass
    if not available:
        return pl.DataFrame()
    return pl.DataFrame(
        read_stacked_columns(history_sql, available, conn=conn)
    )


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
    assert num_cells(conn, config_sql) == 1, (
        "sigma_competition_analysis requires single-cell data."
    )

    os.makedirs(outdir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. RNA synthesis probabilities
    # ------------------------------------------------------------------
    synth_cols = [
        "listeners__rna_synth_prob__actual_rna_synth_prob",
        "listeners__rna_synth_prob__total_rna_init",
        "time",
    ]
    synth_df = _safe_read(history_sql, synth_cols, conn)

    if not synth_df.is_empty() and "listeners__rna_synth_prob__actual_rna_synth_prob" in synth_df.columns:
        probs_col = synth_df["listeners__rna_synth_prob__actual_rna_synth_prob"]
        # probs_col is a list column — explode to get per-TU rows
        time_col = synth_df["time"]
        n_timesteps = len(time_col)

        # Compute mean synthesis prob per TU across all timesteps
        all_probs = np.array(probs_col.to_list())   # (T, n_TUs)
        mean_probs = all_probs.mean(axis=0)          # (n_TUs,)
        n_tus = len(mean_probs)
        tu_indices = np.arange(n_tus)

        prob_df = pl.DataFrame({
            "TU index": tu_indices,
            "Mean synthesis probability": mean_probs,
        })

        chart_probs = (
            alt.Chart(prob_df)
            .mark_bar(size=1)
            .encode(
                x=alt.X("TU index:Q", title="Transcription Unit Index"),
                y=alt.Y("Mean synthesis probability:Q",
                        title="Mean Synthesis Probability"),
                tooltip=["TU index:Q", "Mean synthesis probability:Q"],
            )
            .properties(
                title="Mean RNA Synthesis Probability per TU (sigma competition run)",
                width=700,
                height=300,
            )
        )
        chart_probs.save(os.path.join(outdir, "rna_synth_prob_per_tu.html"))

        # Total initiations over time
        if "listeners__rna_synth_prob__total_rna_init" in synth_df.columns:
            init_df = pl.DataFrame({
                "Time (min)": (time_col - time_col.min()) / 60,
                "Total RNAP initiations": synth_df[
                    "listeners__rna_synth_prob__total_rna_init"
                ],
            })
            chart_init = (
                alt.Chart(init_df)
                .mark_line()
                .encode(
                    x=alt.X("Time (min):Q"),
                    y=alt.Y("Total RNAP initiations:Q"),
                )
                .properties(
                    title="Total RNAP Initiation Events per Timestep",
                    width=600, height=250,
                )
            )
            chart_init.save(os.path.join(outdir, "total_rnap_initiations.html"))

    # ------------------------------------------------------------------
    # 2. RNAP initiation events by RNA class
    # ------------------------------------------------------------------
    rnap_cols = [
        "listeners__rnap_data__rna_init_event",
        "time",
    ]
    rnap_df = _safe_read(history_sql, rnap_cols, conn)

    if not rnap_df.is_empty() and "listeners__rnap_data__rna_init_event" in rnap_df.columns:
        events = np.array(
            rnap_df["listeners__rnap_data__rna_init_event"].to_list()
        )  # (T, n_TUs)
        time_min = (rnap_df["time"] - rnap_df["time"].min()) / 60

        # Sum across all TUs per timestep
        total_per_step = events.sum(axis=1)

        events_df = pl.DataFrame({
            "Time (min)": time_min.to_list(),
            "Initiations": total_per_step.tolist(),
        })
        chart_events = (
            alt.Chart(events_df)
            .mark_line(color="#2196F3")
            .encode(
                x=alt.X("Time (min):Q"),
                y=alt.Y("Initiations:Q", title="RNAP Initiation Events"),
            )
            .properties(
                title="RNAP Initiation Events Over Time",
                width=600, height=250,
            )
        )
        chart_events.save(os.path.join(outdir, "rnap_init_events.html"))

    # ------------------------------------------------------------------
    # 3. Sigma holoenzyme fractions from bulk counts
    #    Uses the same Mauri & Klumpp solver from the process
    # ------------------------------------------------------------------

    # Load sim_data to get bulk molecule indices
    sim_data_path = None
    for exp_paths in sim_data_paths.values():
        for path in exp_paths.values():
            sim_data_path = path
            break
        if sim_data_path:
            break

    if sim_data_path:
        import pickle
        with open(sim_data_path, "rb") as f:
            sd = pickle.load(f)
        bulk_ids = list(
            sd.internal_state.bulk_molecules.bulk_data.fullArray()["id"]
        )

        def _bulk_idx(mol_id):
            try:
                return bulk_ids.index(mol_id)
            except ValueError:
                return None

        rpod_idx = _bulk_idx("RPOD-MONOMER[c]")
        rpos_idx  = _bulk_idx("RPOS-MONOMER[c]")
        rnap_idx  = _bulk_idx("APORNAP-CPLX[c]")

        bulk_df = _safe_read(history_sql, ["bulk", "time"], conn)

        if (not bulk_df.is_empty() and "bulk" in bulk_df.columns
                and rpod_idx is not None and rpos_idx is not None):

            N_A = 6.022e23
            V   = 1.32e-15
            K_E70_mol = 1.0  * 1e-9 * N_A * V
            K_ES_mol  = 20.0 * 1e-9 * N_A * V

            bulk_list  = bulk_df["bulk"].to_list()
            time_min   = ((bulk_df["time"] - bulk_df["time"].min()) / 60).to_list()

            f_rpod_list, f_rpos_list = [], []
            for row in bulk_list:
                E   = float(row[rnap_idx])  if rnap_idx  is not None else 4244.0
                s70 = float(row[rpod_idx])
                sS  = float(row[rpos_idx])
                fracs = sigma_holoenzyme_fractions(E, s70, sS, K_E70_mol, K_ES_mol)
                f_rpod_list.append(fracs[0])
                f_rpos_list.append(fracs[1])

            sigma_df = pl.DataFrame({
                "Time (min)": time_min + time_min,
                "Fraction": f_rpod_list + f_rpos_list,
                "Sigma factor": (
                    ["RpoD (σ70)"] * len(time_min)
                    + ["RpoS (σ38)"] * len(time_min)
                ),
            })

            chart_sigma = (
                alt.Chart(sigma_df)
                .mark_line()
                .encode(
                    x=alt.X("Time (min):Q"),
                    y=alt.Y(
                        "Fraction:Q",
                        title="Holoenzyme fraction",
                        scale=alt.Scale(domain=[0, 1]),
                    ),
                    color=alt.Color(
                        "Sigma factor:N",
                        scale=alt.Scale(
                            domain=["RpoD (σ70)", "RpoS (σ38)"],
                            range=["#1565C0", "#B71C1C"],
                        ),
                    ),
                )
                .properties(
                    title=(
                        "Sigma Factor Holoenzyme Fractions Over Time "
                        "(Mauri & Klumpp 2014 equilibrium model)"
                    ),
                    width=600,
                    height=300,
                )
            )
            chart_sigma.save(os.path.join(outdir, "sigma_fractions.html"))
            sigma_df.write_csv(os.path.join(outdir, "sigma_fractions.csv"))

    # ------------------------------------------------------------------
    # 4. Inactive RNAP pool over time
    # ------------------------------------------------------------------
    if sim_data_path and rnap_idx is not None and not bulk_df.is_empty():
        pool_time = ((bulk_df["time"] - bulk_df["time"].min()) / 60).to_list()
        pool_counts = [float(row[rnap_idx]) for row in bulk_df["bulk"].to_list()]
        pool_plot_df = pl.DataFrame({
            "Time (min)": pool_time,
            "Inactive RNAP count": pool_counts,
        })
        chart_pool = (
            alt.Chart(pool_plot_df)
            .mark_line(color="#37474F")
            .encode(
                x=alt.X("Time (min):Q"),
                y=alt.Y("Inactive RNAP count:Q"),
            )
            .properties(
                title="Inactive Core RNAP Pool Over Time",
                width=600, height=250,
            )
        )
        chart_pool.save(os.path.join(outdir, "inactive_rnap_pool.html"))
