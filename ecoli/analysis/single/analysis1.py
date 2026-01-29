import os
from duckdb import DuckDBPyConnection
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Loading Simdata to obtain the bulk id labels
from ecoli.library.sim_data import LoadSimData

from cycler import cycler

# Query to select for bulk and time from the test_installation run
conn = DuckDBPyConnection
query_dict = {
    "experiment_id": "test_installation",
    "variant": 0,
    "lineage_seed": 0,
    "generation": 1,
}

# Query to select unique and time columns from ALL parquet files
query = """
    SELECT Bulk, time FROM read_parquet("/Users/nayamatkhantanvir/Documents/code/vEcoli/out/stationary_phase_transcript_initiation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=*/*.pq")
    ORDER BY time
"""

# Order the rows and convert to pandas dataframe
# try:
#     db_bulk = duckdb.sql(query)  # Run DuckDB SQL request
#     db_bulk = db_bulk.df()
#     print(f"Successfully loaded {len(db_bulk)} rows from Parquet file")
# except Exception as e:
#     print(f"Error executing DuckDB query: {e}")
#     raise
db_bulk = duckdb.sql(query)  # Run DuckDB SQL request
db_bulk = db_bulk.df()
# Convert bulk column to matrix -- a vector of molecule counts at each time step
bulk_state_mtx = np.stack(db_bulk["bulk"].values)

sim_data_default = "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/parca/kb/simData.cPickle"
sim_data = LoadSimData(sim_data_default).sim_data
bulk_molecule_ids = sim_data.internal_state.bulk_molecules.bulk_data["id"].tolist()

# Color palettes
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

# RBG colors definitions
COLORS = ["#%02x%02x%02x" % (color[0], color[1], color[2]) for color in COLORS_256]

# Let's try some common molecules that are likely to be in the simulation
# Common metabolites and proteins in E. coli
common_molecules = [
      # ATP in cytosol
    "OXYS-RNA[c]",  # GTP in cytosol
      # Cysteine in cytosol
    "6S-RNA[c]",  # Methionine in cytosol
      # Arginine in cytosol

    "SPOT-MONOMER[c]",
    "RNA0-141[c]",
    "RPOS-MONOMER[c]",
    "RPRA-RNA[c]",
    "SRAJ-RNA[c]",
    "RNA0-282[c]",
    "TU0-14004[c]",
    "CPLX0-3962[c]",
    "CPLX0-3953[c]",


]

# Check which molecules exist in our simulation
existing_molecules = []
for molecule in common_molecules:
    if molecule in bulk_molecule_ids:
        existing_molecules.append(molecule)

if not existing_molecules:
    print("None of our common molecules were found in the simulation.")
    # Let's get some molecules that do exist in the simulation
    print("Here are some molecules that exist in the simulation:")
    for i, mol in enumerate(bulk_molecule_ids[:20]):  # Show first 20 molecules
        print(f"{i + 1}. {mol}")

    # Let's select some of these for plotting
    # For example, take the first 8 molecules (adjust as needed)
    existing_molecules = bulk_molecule_ids[:8]

print(f"Plotting {len(existing_molecules)} molecules: {existing_molecules}")

time_min = (db_bulk["time"] - db_bulk["time"].min()) / 60
qs_df = pd.DataFrame({"Time (min)": time_min})

# Add molecule data to the dataframe
for molecule in existing_molecules:
    try:
        if molecule in bulk_molecule_ids:  # check if molecule exists in the simulation
            idx = bulk_molecule_ids.index(molecule)  # column index of the molecule in bulk
            trajectory = bulk_state_mtx[:, idx]  # extract timecourse for this molecule

            if trajectory[0] != 0:  # Avoid division by zero
                qs_df[molecule] = trajectory / trajectory[0]  # normalize to initial value
            else:
                qs_df[molecule] = trajectory  # don't normalize if initial value is 0
            print(f"Successfully added {molecule} to plot dataframe")
    except Exception as e:
        print(f"Error processing molecule {molecule}: {e}")

plt.rcParams["axes.prop_cycle"] = cycler(color=COLORS)

# Generate plots
plt.figure(figsize=(14, 8))

for molecule in existing_molecules:
    if molecule in qs_df.columns:
        plt.plot(qs_df["Time (min)"], qs_df[molecule], label=molecule)

plt.xlabel("Time (min)")
plt.ylabel("Normalized Abundance")
plt.title("Molecule Dynamics (normalized to initial value)")
plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

# Create a second plot with absolute values (not normalized)
plt.figure(figsize=(14, 8))

for molecule in existing_molecules:
    if molecule in bulk_molecule_ids:
        idx = bulk_molecule_ids.index(molecule)
        plt.plot(qs_df["Time (min)"], bulk_state_mtx[:, idx], label=molecule)

plt.xlabel("Time (min)")
plt.ylabel("Molecule Count")
plt.title("Molecule Dynamics (absolute counts)")
plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

# Save both plots
outdir = "out/plots"
os.makedirs(outdir, exist_ok=True)
plt.figure(1)
plt.savefig(os.path.join(outdir, "molecule_dynamics.png"), dpi=300)
plt.figure(2)
plt.savefig(os.path.join(outdir, "molecule_dynamics_1.png"), dpi=300)

plt.show()