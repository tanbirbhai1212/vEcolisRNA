"""
Dynamic Sigma Factor Competition Analysis
==========================================
Reads whole-cell simulation output and produces an interactive
multi-panel dashboard using the Mauri & Klumpp (2014) equilibrium
equations applied to the actual simulated molecule counts.

Registered as a single-cell analysis — add to any config under:
    "analysis_options": {"single": {"sigma_competition_dynamic": {}}}

Reference: Mauri M, Klumpp S (2014) PLoS Comput Biol 10(10): e1003845
"""

import os
import pickle
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from duckdb import DuckDBPyConnection

from ecoli.library.parquet_emitter import num_cells, read_stacked_columns
from ecoli.processes.new_transcript_initiation_toy import (
    _solve_two_sigma,
    sigma_holoenzyme_fractions,
)

# ---------------------------------------------------------------------------
# Mauri & Klumpp (2014) Table 1 parameters
# ---------------------------------------------------------------------------
N_A   = 6.022e23
V     = 1.32e-15          # L — average E. coli cell volume
K_E70_NM  = 1.0           # nM — RpoD-core Kd  (Table 1)
K_ES_NM   = 20.0          # nM — RpoS-core Kd  (Fig. 6)
K_E70_MOL = K_E70_NM  * 1e-9 * N_A * V
K_ES_MOL  = K_ES_NM   * 1e-9 * N_A * V
ALPHA_PPGPP = 0.005       # ppGpp sensitivity on K_E70 (per µM)


def _safe_read(history_sql, columns, conn):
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


def _get_bulk_indices(sim_data_path):
    """Return dict of molecule → bulk array index from sim_data pickle."""
    with open(sim_data_path, "rb") as f:
        sd = pickle.load(f)
    ids = list(sd.internal_state.bulk_molecules.bulk_data.fullArray()["id"])
    mols = ["RPOD-MONOMER[c]", "RPOS-MONOMER[c]",
            "APORNAP-CPLX[c]", "GUANOSINE-5DP-3DP[c]"]
    return {m: ids.index(m) for m in mols if m in ids}


# ---------------------------------------------------------------------------
# Main plot function — called by runscripts/analysis.py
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
        "sigma_competition_dynamic requires single-cell data."
    )
    os.makedirs(outdir, exist_ok=True)

    # Get sim_data path
    sim_data_path = None
    for exp_paths in sim_data_paths.values():
        for path in exp_paths.values():
            sim_data_path = path
            break
        if sim_data_path:
            break

    if sim_data_path is None:
        print("sigma_competition_dynamic: no sim_data_path found, skipping.")
        return

    idx = _get_bulk_indices(sim_data_path)
    rpod_i = idx.get("RPOD-MONOMER[c]")
    rpos_i = idx.get("RPOS-MONOMER[c]")
    rnap_i = idx.get("APORNAP-CPLX[c]")
    ppgpp_i = idx.get("GUANOSINE-5DP-3DP[c]")

    # Read bulk + listeners
    bulk_df = _safe_read(history_sql, ["bulk", "time"], conn)
    if bulk_df.is_empty() or "bulk" not in bulk_df.columns:
        print("sigma_competition_dynamic: bulk column not found.")
        return

    bulk_list = bulk_df["bulk"].to_list()
    time_s    = bulk_df["time"].to_list()
    t0        = min(time_s)
    time_min  = [(t - t0) / 60 for t in time_s]

    # Extract molecule counts
    rpod_c  = [float(row[rpod_i])  for row in bulk_list]
    rpos_c  = [float(row[rpos_i])  for row in bulk_list]
    rnap_c  = [float(row[rnap_i])  for row in bulk_list]
    ppgpp_c = [float(row[ppgpp_i]) for row in bulk_list]
    ppgpp_uM = [c / (N_A * V) * 1e6 for c in ppgpp_c]

    # Compute holoenzyme fractions using Mauri & Klumpp Eq. 3-8
    # Apply ppGpp modulation on K_E70 (Eq. 2 + Jishage 2002)
    f70_list, fS_list = [], []
    Es70_list, EsS_list, Efree_list = [], [], []

    for E, s70, sS, pp_uM in zip(rnap_c, rpod_c, rpos_c, ppgpp_uM):
        K70_eff = K_E70_MOL * np.exp(ALPHA_PPGPP * pp_uM)
        Es70, EsS = _solve_two_sigma(E, s70, sS, K70_eff, K_ES_MOL)
        total = Es70 + EsS
        f70_list.append(Es70 / total if total > 0 else 1.0)
        fS_list.append(EsS  / total if total > 0 else 0.0)
        Es70_list.append(Es70)
        EsS_list.append(EsS)
        Efree_list.append(max(0.0, E - Es70 - EsS))

    n = len(time_min)

    # ------------------------------------------------------------------
    # Panel 1 — ppGpp concentration
    # ------------------------------------------------------------------
    p1 = (
        alt.Chart(pl.DataFrame({"Time (min)": time_min, "ppGpp (µM)": ppgpp_uM}))
        .mark_line(color="#E65100", strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("ppGpp (µM):Q", title="ppGpp (µM)"),
            tooltip=["Time (min):Q", "ppGpp (µM):Q"],
        )
        .properties(
            title="ppGpp Concentration (stringent response alarmone)",
            width=650, height=180,
        )
    )

    # ------------------------------------------------------------------
    # Panel 2 — RpoS and RpoD molecule counts
    # ------------------------------------------------------------------
    counts_df = pl.DataFrame({
        "Time (min)": time_min * 2,
        "Molecules":  rpos_c + rpod_c,
        "Sigma":      ["RpoS (σ38)"] * n + ["RpoD (σ70)"] * n,
    })
    p2 = (
        alt.Chart(counts_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Molecules:Q", title="Sigma factor molecules"),
            color=alt.Color(
                "Sigma:N",
                scale=alt.Scale(
                    domain=["RpoD (σ70)", "RpoS (σ38)"],
                    range=["#1565C0", "#B71C1C"],
                ),
            ),
            tooltip=["Time (min):Q", "Molecules:Q", "Sigma:N"],
        )
        .properties(
            title="RpoD and RpoS Molecule Counts (from whole-cell simulation)",
            width=650, height=180,
        )
    )

    # ------------------------------------------------------------------
    # Panel 3 — Sigma holoenzyme fractions (Mauri & Klumpp Eq. 3-8)
    # ------------------------------------------------------------------
    frac_df = pl.DataFrame({
        "Time (min)": time_min * 2,
        "Fraction":   f70_list + fS_list,
        "Sigma":      ["RpoD (σ70)"] * n + ["RpoS (σ38)"] * n,
    })
    p3 = (
        alt.Chart(frac_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Fraction:Q",
                    title="Holoenzyme fraction",
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "Sigma:N",
                scale=alt.Scale(
                    domain=["RpoD (σ70)", "RpoS (σ38)"],
                    range=["#1565C0", "#B71C1C"],
                ),
            ),
            tooltip=["Time (min):Q", "Fraction:Q", "Sigma:N"],
        )
        .properties(
            title=(
                "Sigma Holoenzyme Fractions — Mauri & Klumpp (2014) Eq. 3-8 "
                f"[K_E70={K_E70_NM} nM, K_ES={K_ES_NM} nM]"
            ),
            width=650, height=200,
        )
    )

    # ------------------------------------------------------------------
    # Panel 4 — Holoenzyme molecule counts
    # ------------------------------------------------------------------
    holo_df = pl.DataFrame({
        "Time (min)":  time_min * 2,
        "Molecules":   Es70_list + EsS_list,
        "Holoenzyme":  ["E·σ70"] * n + ["E·σS"] * n,
    })
    p4 = (
        alt.Chart(holo_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Molecules:Q", title="Holoenzyme molecules"),
            color=alt.Color(
                "Holoenzyme:N",
                scale=alt.Scale(
                    domain=["E·σ70", "E·σS"],
                    range=["#1565C0", "#B71C1C"],
                ),
            ),
            tooltip=["Time (min):Q", "Molecules:Q", "Holoenzyme:N"],
        )
        .properties(
            title="Holoenzyme Molecule Counts (E·σ70 and E·σS)",
            width=650, height=180,
        )
    )

    # ------------------------------------------------------------------
    # Panel 5 — Free core RNAP
    # ------------------------------------------------------------------
    p5 = (
        alt.Chart(pl.DataFrame({
            "Time (min)": time_min,
            "Free core RNAP": Efree_list,
        }))
        .mark_line(color="#37474F", strokeWidth=2)
        .encode(
            x=alt.X("Time (min):Q"),
            y=alt.Y("Free core RNAP:Q"),
            tooltip=["Time (min):Q", "Free core RNAP:Q"],
        )
        .properties(
            title="Free Core RNAP Pool (E_free = E_total − E·σ70 − E·σS)",
            width=650, height=180,
        )
    )

    # ------------------------------------------------------------------
    # Panel 6 — Phase portrait: RpoS vs f_RpoS coloured by ppGpp
    # ------------------------------------------------------------------
    p6 = (
        alt.Chart(pl.DataFrame({
            "RpoS (molecules)": rpos_c,
            "RpoS fraction":    fS_list,
            "ppGpp (µM)":       ppgpp_uM,
            "Time (min)":       time_min,
        }))
        .mark_circle(size=20, opacity=0.7)
        .encode(
            x=alt.X("RpoS (molecules):Q"),
            y=alt.Y("RpoS fraction:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "ppGpp (µM):Q",
                scale=alt.Scale(scheme="orangered"),
                title="ppGpp (µM)",
            ),
            tooltip=["Time (min):Q", "RpoS (molecules):Q",
                     "RpoS fraction:Q", "ppGpp (µM):Q"],
        )
        .properties(
            title="Phase Portrait: RpoS abundance vs holoenzyme fraction (coloured by ppGpp)",
            width=650, height=280,
        )
    )

    # ------------------------------------------------------------------
    # Combine into dashboard
    # ------------------------------------------------------------------
    dashboard = alt.vconcat(p1, p2, p3, p4, p5, p6).properties(
        title=alt.TitleParams(
            "Sigma Factor Competition Dynamics — Mauri & Klumpp (2014) "
            "applied to vEcoli whole-cell simulation output",
            fontSize=15,
            anchor="middle",
        )
    )

    out_path = os.path.join(outdir, "sigma_competition_dynamic.html")
    dashboard.save(out_path)

    # Save CSV for downstream analysis
    pl.DataFrame({
        "time_min":    time_min,
        "ppgpp_uM":    ppgpp_uM,
        "rpod_count":  rpod_c,
        "rpos_count":  rpos_c,
        "rnap_count":  rnap_c,
        "f_rpod":      f70_list,
        "f_rpos":      fS_list,
        "Es70":        Es70_list,
        "EsS":         EsS_list,
        "E_free":      Efree_list,
    }).write_csv(os.path.join(outdir, "sigma_competition_dynamic.csv"))
