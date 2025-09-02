import os
from typing import Any
import numpy as np
import pandas as pd

from duckdb import DuckDBPyConnection
import duckdb

from ecoli.library.sim_data import LoadSimData
import matplotlib.pyplot as plt


COLORS_256 = [  # From colorbrewer2.org, qualitative 8-class set 1
    [228, 26, 28],
    [55, 126, 184],
    [77, 175, 74],
    [152, 78, 163],
    [255, 127, 0],
    [255, 255, 51],
    [166, 86, 40],
    [247, 129, 191],
]

COLORS = ["#%02x%02x%02x" % (color[0], color[1], color[2]) for color in COLORS_256]


def plot(
    params: dict[str, Any],
    conn: DuckDBPyConnection,
    history_sql: str,  # query in the plot function nested
    config_sql: str,  #
    success_sql: str,
    sim_data_paths: dict[str, dict[int, str]],  # first level is experiment id,
    validation_data_paths: list[str],
    outdir: str,
    variant_metadata: dict[str, dict[int, Any]],
    variant_names: dict[str, str],
):
    with open(os.path.join(outdir, "history_sql.txt"), "w") as f:
        f.write(history_sql)

    query = f"""
        SELECT bulk,time FROM ({history_sql})
        ORDER BY time
    """

# First establish database connection and run query
    query = """
        SELECT bulk,time FROM read_parquet("/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=0/400.pq", hive_partitioning=true)
        WHERE variant=0
        AND lineage_seed=0
        AND generation=1
        ORDER BY time
    """

# Execute query and store results
    db_bulk = duckdb.sql(query).df()

# Now you can print the length and continue with the plot generation
    print("Number of rows in db_bulk:", len(db_bulk))

