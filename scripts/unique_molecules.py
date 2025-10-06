import os
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random

# Loading Simdata to obtain the bulk id labels
from ecoli.library.sim_data import LoadSimData
from cycler import cycler

# Create output directory
plots_dir = "out/plots"
os.makedirs(plots_dir, exist_ok=True)

# Path to your simulation data
sim_data_default = "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/parca/kb/simData.cPickle"
parquet_path = "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=0/400.pq"


sim_data = LoadSimData(sim_data_default).sim_data
# Query to select unique and time columns from ALL parquet files
query = """
    SELECT unique, time FROM read_parquet("/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=*/*.pq")
    ORDER BY time
"""

unique_molecule_ids = (
                sim_data.internal_state.unique_molecule.unique_molecule_masses[
                    "id"
                ].tolist()
            )
print(f"\nTotal number of unique molecules: {len(unique_molecule_ids)}")
print("\nFirst 10 unique molecules:")
for i, molecule in enumerate(unique_molecule_ids[:20]):
    print(f"{i + 1}. {molecule}")

