import os
from duckdb import DuckDBPyConnection
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Loading Simdata to obtain the bulk id labels
from ecoli.library.sim_data import LoadSimData
from cycler import cycler

# Create output directory
plots_dir = "scripts/plots"
os.makedirs(plots_dir, exist_ok=True)

# Path to your simulation data
sim_data_default = "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/parca/kb/simData.cPickle"
parquet_path = "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=0/400.pq"

print("Loading simulation data...")
sim_data = LoadSimData(sim_data_default).sim_data
bulk_molecule_ids = sim_data.internal_state.bulk_molecules.bulk_data["id"].tolist()

# List of small RNAs to plot
small_rna_list = [
    "G0-9985",
    "G0-8881",
    "G0-8895",
    "G0-17078",
    "G0-17079",
    "G0-17080",
    "G0-10738",
    "G0-17101",
    "G0-17102",
    "G0-17103",
    "EG31116",
    "G0-17104"
]

# Check which of these RNAs exist in the simulation
small_rna_to_plot = []
for rna_base in small_rna_list:
    # Try with different compartment tags
    for compartment in ['c', 'p', 'e', 'n', 'i', 'o']:
        rna_with_compartment = f"{rna_base}[{compartment}]"
        if rna_with_compartment in bulk_molecule_ids:
            small_rna_to_plot.append(rna_with_compartment)
            print(f"Found {rna_with_compartment} in simulation")
            break
    # Also try without compartment tag
    if rna_base in bulk_molecule_ids:
        small_rna_to_plot.append(rna_base)
        print(f"Found {rna_base} in simulation (no compartment)")

# If none found with compartment tags, try with RNA suffix
if not small_rna_to_plot:
    for rna_base in small_rna_list:
        for compartment in ['c', 'p', 'e', 'n', 'i', 'o']:
            rna_with_compartment = f"{rna_base}_RNA[{compartment}]"
            if rna_with_compartment in bulk_molecule_ids:
                small_rna_to_plot.append(rna_with_compartment)
                print(f"Found {rna_with_compartment} in simulation")
                break

# If still none found, try searching for partial matches
if not small_rna_to_plot:
    print("No exact matches found, searching for partial matches...")
    for rna_base in small_rna_list:
        pattern = rna_base.replace('-', '')  # Try without hyphens
        matches = [mol for mol in bulk_molecule_ids if pattern in mol]
        if matches:
            print(f"Found {len(matches)} partial matches for {rna_base}")
            for match in matches[:3]:  # Show first 3 matches
                print(f"  - {match}")
            small_rna_to_plot.extend(matches[:2])  # Add first 2 matches

print(f"Selected {len(small_rna_to_plot)} small RNA molecules for plotting")

# If we still don't have any RNAs to plot, use any RNA molecules found in the simulation
if not small_rna_to_plot:
    print("No matches found for requested RNAs. Using available RNA molecules instead.")
    rna_molecules = [mol for mol in bulk_molecule_ids if '_RNA' in mol]
    small_rna_to_plot = rna_molecules[:10]  # Take the first 10 RNA molecules
    print(f"Selected {len(small_rna_to_plot)} alternative RNA molecules for plotting")

# Query simulation data for time series
print("Querying simulation data...")
query = f"""
    SELECT bulk, time FROM read_parquet('{parquet_path}')
    ORDER BY time
"""

try:
    db_bulk = duckdb.sql(query)
    db_bulk = db_bulk.df()
    print(f"Successfully loaded {len(db_bulk)} time points from Parquet file")
except Exception as e:
    print(f"Error executing DuckDB query: {e}")
    raise

# Convert bulk column to matrix
bulk_state_mtx = np.stack(db_bulk["bulk"].values)
print(f"Bulk state matrix shape: {bulk_state_mtx.shape}")

# Prepare data for plotting
time_min = (db_bulk["time"] - db_bulk["time"].min()) / 60
rna_df = pd.DataFrame({"Time (min)": time_min})

# Color definitions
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

# Add RNA data to dataframe
for rna in small_rna_to_plot:
    if rna in bulk_molecule_ids:
        idx = bulk_molecule_ids.index(rna)
        trajectory = bulk_state_mtx[:, idx]

        # Add to plotting dataframe
        if trajectory[0] != 0:
            rna_df[rna] = trajectory / trajectory[0]  # Normalize
        else:
            rna_df[rna] = trajectory
        print(f"Added {rna} to plot dataframe")

# Plot small RNA dynamics
plt.rcParams["axes.prop_cycle"] = cycler(color=COLORS)

# Normalized plot
plt.figure(figsize=(14, 8))
for rna in small_rna_to_plot:
    if rna in rna_df.columns:
        # Get a short label for the plot legend
        if '[' in rna:
            label = rna.split('[')[0]
        else:
            label = rna
        plt.plot(rna_df["Time (min)"], rna_df[rna], label=label, linewidth=2)

plt.xlabel("Time (min)", fontsize=12)
plt.ylabel("Normalized Abundance", fontsize=12)
plt.title("Small RNA Dynamics (normalized to initial value)", fontsize=14)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
plt.tight_layout()

normalized_plot_path = os.path.join(plots_dir, "requested_RNA_dynamics_normalized.png")
plt.savefig(normalized_plot_path, dpi=300)
print(f"Saved normalized RNA plot to {normalized_plot_path}")

# Absolute values plot
plt.figure(figsize=(14, 8))
for rna in small_rna_to_plot:
    if rna in bulk_molecule_ids:
        idx = bulk_molecule_ids.index(rna)
        if '[' in rna:
            label = rna.split('[')[0]
        else:
            label = rna
        plt.plot(rna_df["Time (min)"], bulk_state_mtx[:, idx], label=label, linewidth=2)

plt.xlabel("Time (min)", fontsize=12)
plt.ylabel("Molecule Count", fontsize=12)
plt.title("Small RNA Dynamics (absolute counts)", fontsize=14)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
plt.tight_layout()

absolute_plot_path = os.path.join(plots_dir, "requested_RNA_dynamics_absolute.png")
plt.savefig(absolute_plot_path, dpi=300)
print(f"Saved absolute RNA plot to {absolute_plot_path}")

# Log scale plot
plt.figure(figsize=(14, 8))
for rna in small_rna_to_plot:
    if rna in bulk_molecule_ids:
        idx = bulk_molecule_ids.index(rna)
        values = bulk_state_mtx[:, idx]
        if '[' in rna:
            label = rna.split('[')[0]
        else:
            label = rna
        # Add small value to avoid log(0)
        plt.plot(rna_df["Time (min)"], values + 1e-10, label=label, linewidth=2)

plt.xlabel("Time (min)", fontsize=12)
plt.ylabel("Molecule Count (log scale)", fontsize=12)
plt.title("Small RNA Dynamics (log scale)", fontsize=14)
plt.grid(True, linestyle='--', alpha=0.7)
plt.yscale('log')
plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
plt.tight_layout()

log_plot_path = os.path.join(plots_dir, "requested_RNA_dynamics_log_scale.png")
plt.savefig(log_plot_path, dpi=300)
print(f"Saved log-scale RNA plot to {log_plot_path}")

print(f"\nCompleted plotting requested small RNA dynamics. Plot images are in: {plots_dir}")