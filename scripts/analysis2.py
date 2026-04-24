import os
from duckdb import DuckDBPyConnection
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Loading Simdata to obtain the bulk id labels

from ecoli.library.sim_data import LoadSimData# Loading Simdata to obtain the bulk id labels
from ecoli.library.sim_data import LoadSimData

from cycler import cycler


from cycler import cycler


# Query to select for bulk and time from the test_installation run
conn = DuckDBPyConnection
query_dict = {
    "experiment_id": "test_installation",
    "variant": 0,
    "lineage_seed": 0,
    "generation": 1,
}

# Replace your current query with a glob pattern
# Query to select unique and time columns from ALL parquet files
query = """
    SELECT unique, time FROM read_parquet("/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=*/*.pq")
    ORDER BY time
"""

# Order the rows and convert to pandas dataframe
# Order the rows and convert to pandas dataframe
# Order the rows and convert to pandas dataframe
try:
    db_unique = duckdb.sql(query)  # Run DuckDB SQL request
    db_unique = db_unique.df()
    print(f"Successfully loaded {len(db_unique)} rows from all Parquet files")
except Exception as e:
    print(f"Error executing DuckDB query: {e}")
    raise

# Convert unique column to matrix -- a vector of molecule counts at each time step
unique_state_mtx = np.stack(db_unique["unique"].values)

# Load unique molecule IDs instead of bulk molecule IDs
unique_molecule_ids = sim_data.internal_state.unique_molecule.unique_molecule_masses["id"].tolist()

# Update the rest of your code to use unique molecules
existing_molecules = []
for molecule in common_molecules:
    if molecule in unique_molecule_ids:
        existing_molecules.append(molecule)

if not existing_molecules:
    print("None of our common molecules were found in the unique molecules.")
    print("Here are some unique molecules that exist in the simulation:")
    for i, mol in enumerate(unique_molecule_ids[:20]):  # Show first 20 molecules
        print(f"{i + 1}. {mol}")
    existing_molecules = unique_molecule_ids[:8]

print(f"Plotting {len(existing_molecules)} unique molecules: {existing_molecules}")

time_min = (db_unique["time"] - db_unique["time"].min()) / 60
qs_df = pd.DataFrame({"Time (min)": time_min})

# Add unique molecule data to the dataframe
for molecule in existing_molecules:
    try:
        if molecule in unique_molecule_ids:
            idx = unique_molecule_ids.index(molecule)
            trajectory = unique_state_mtx[:, idx]

            if trajectory[0] != 0:
                qs_df[molecule] = trajectory / trajectory[0]
            else:
                qs_df[molecule] = trajectory
            print(f"Successfully added unique molecule {molecule} to plot dataframe")
    except Exception as e:
        print(f"Error processing unique molecule {molecule}: {e}")
# Update the rest of your code to use unique molecules
existing_molecules = []
for molecule in unique_molecules:
    if molecule in unique_molecule_ids:
        existing_molecules.append(molecule)

if not existing_molecules:
    print("None of our common molecules were found in the unique molecules.")
    print("Here are some unique molecules that exist in the simulation:")
    for i, mol in enumerate(unique_molecule_ids[:20]):  # Show first 20 molecules
        print(f"{i + 1}. {mol}")
    existing_molecules = unique_molecule_ids[:8]

print(f"Plotting {len(existing_molecules)} unique molecules: {existing_molecules}")

time_min = (db_unique["time"] - db_unique["time"].min()) / 60
qs_df = pd.DataFrame({"Time (min)": time_min})

# Add unique molecule data to the dataframe
for molecule in existing_molecules:
    try:
        if molecule in unique_molecule_ids:
            idx = unique_molecule_ids.index(molecule)
            trajectory = unique_state_mtx[:, idx]

            if trajectory[0] != 0:
                qs_df[molecule] = trajectory / trajectory[0]
            else:
                qs_df[molecule] = trajectory
            print(f"Successfully added unique molecule {molecule} to plot dataframe")
    except Exception as e:
        print(f"Error processing unique molecule {molecule}: {e}")

# Update plot titles
plt.title("Unique Molecule Dynamics (normalized to initial value)")
# ... and later ...
plt.title("Unique Molecule Dynamics (absolute counts)")

# Update the absolute counts plot
for molecule in existing_molecules:
    if molecule in unique_molecule_ids:
        idx = unique_molecule_ids.index(molecule)
        plt.plot(qs_df["Time (min)"], unique_state_mtx[:, idx], label=molecule)

# Update output file names
plt.savefig(os.path.join( "unique_molecule_dynamics_normalized.png"), dpi=300)
plt.savefig(os.path.join( "unique_molecule_dynamics_absolute.png"), dpi=300)
