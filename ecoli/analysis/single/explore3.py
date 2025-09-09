import os
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cycler import cycler

# Loading Simdata to obtain the bulk id labels
from ecoli.library.sim_data import LoadSimData

# Create output directory
plots_dir = "out/plots"
os.makedirs(plots_dir, exist_ok=True)

# Path to your simulation data
sim_data_default = "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/parca/kb/simData.cPickle"
parquet_path = "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=0/400.pq"

print("Loading simulation data...")
sim_data = LoadSimData(sim_data_default).sim_data
bulk_molecule_ids = sim_data.internal_state.bulk_molecules.bulk_data["id"].tolist()

# First, let's explore what columns are available in the Parquet file
print("Exploring available columns in Parquet file...")
try:
    # Get column names from the parquet file
    columns_query = f"DESCRIBE SELECT * FROM read_parquet('{parquet_path}')"
    columns_info = duckdb.sql(columns_query).df()
    print("Available columns:")
    for col in columns_info["column_name"]:
        print(f"  {col}")
except Exception as e:
    print(f"Error getting column info: {e}")

# Query bulk data and available listener columns from simulation
print("Querying simulation data from Parquet...")
# Start with a basic query to get bulk and time data, plus any listener columns we can find
query = f"""
    SELECT 
        bulk, 
        time,
        listeners__mass__rna_mass,
        listeners__mass__dna_mass,
        listeners__mass__dry_mass,
        listeners__mass__protein_mass
    FROM read_parquet('{parquet_path}')
    ORDER BY time
"""

try:
    db_data = duckdb.sql(query)
    db_data = db_data.df()
    print(f"Successfully loaded {len(db_data)} time points from Parquet file")
except Exception as e:
    print(f"Error executing DuckDB query: {e}")
    # Fallback to just bulk and time if listener columns aren't available as expected
    fallback_query = f"""
        SELECT bulk, time FROM read_parquet('{parquet_path}')
        ORDER BY time
    """
    try:
        db_data = duckdb.sql(fallback_query)
        db_data = db_data.df()
        print(
            f"Fallback: Successfully loaded {len(db_data)} time points (bulk and time only)"
        )
    except Exception as fallback_e:
        print(f"Fallback query also failed: {fallback_e}")
        raise

# Convert time to minutes
time_min = (db_data["time"] - db_data["time"].min()) / 60

# Look for small RNAs and miscRNA in bulk data
print("\nLooking for small RNAs in bulk data...")
small_rnas_bulk = []
misc_rnas_bulk = []

for mol in bulk_molecule_ids:
    # Look for RNA molecules that are not tRNA or rRNA (likely small RNAs)
    if "RNA" in mol and "tRNA" not in mol and "rRNA" not in mol and "mRNA" not in mol:
        if "misc" in mol.lower():
            misc_rnas_bulk.append(mol)
        else:
            small_rnas_bulk.append(mol)

# Also look for specific small RNA names known in E. coli
known_small_rnas = [
    # Common E. coli small RNAs
    "DsrA",
    "RprA",
    "ArcZ",
    "OxyS",
    "RyhB",
    "Spot42",
    "CsrB",
    "CsrC",
    "OmrA",
    "OmrB",
    "MicA",
    "MicF",
    "GcvB",
    "SgrS",
    "FnrS",
    "ChiX",
    "MgrR",
    "RydC",
    "RseX",
    "SroA",
    "SroB",
    "SroC",
    "SroD",
    "SroE",
]

for srna_name in known_small_rnas:
    # Try different variations and compartments
    for variation in [srna_name, srna_name.upper(), srna_name.lower()]:
        for suffix in ["", "_RNA", "-RNA"]:
            for compartment in ["", "[c]", "[p]", "[e]"]:
                test_id = f"{variation}{suffix}{compartment}"
                if test_id in bulk_molecule_ids and test_id not in small_rnas_bulk:
                    small_rnas_bulk.append(test_id)
                    print(f"Found small RNA: {test_id}")

print(f"Found {len(small_rnas_bulk)} potential small RNAs in bulk data")
print(f"Found {len(misc_rnas_bulk)} misc RNAs in bulk data")

# Extract bulk data for small RNAs
bulk_state_mtx = np.stack(db_data["bulk"].values)
print(f"Bulk state matrix shape: {bulk_state_mtx.shape}")

# Extract mass data from available columns
misc_rna_mass_data = []
rna_mass_data = []

# Check if we have the RNA mass column available
if "listeners__mass__rna_mass" in db_data.columns:
    rna_mass_data = db_data["listeners__mass__rna_mass"].tolist()
    print("RNA mass data extracted from listeners__mass__rna_mass")
else:
    print("RNA mass data not available in expected format")
    rna_mass_data = [0.0] * len(db_data)

# For miscRNA mass, we'll need to calculate it differently since it's not directly available
# For now, we'll set it to a placeholder
misc_rna_mass_data = [0.0] * len(db_data)
print("miscRNA mass data not available in this format - using placeholder values")

# Color definitions
COLORS_256 = [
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
plt.rcParams["axes.prop_cycle"] = cycler(color=COLORS)

# Plot 1: RNA mass over time from listener (if available)
if rna_mass_data and any(val > 0 for val in rna_mass_data):
    plt.figure(figsize=(12, 6))
    plt.plot(
        time_min,
        rna_mass_data,
        linewidth=2.5,
        label="Total RNA mass (fg)",
        color=COLORS[1],
    )
    plt.xlabel("Time (min)", fontsize=12)
    plt.ylabel("Mass (fg)", fontsize=12)
    plt.title("Total RNA Mass Over Time (from Mass Listener)", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()
    plt.tight_layout()

    rna_mass_plot_path = os.path.join(plots_dir, "total_rna_mass_timeline.png")
    plt.savefig(rna_mass_plot_path, dpi=300)
    print(f"Saved RNA mass plot to {rna_mass_plot_path}")

    # Save to CSV
    csv_dir = "scripts/csv"
    os.makedirs(csv_dir, exist_ok=True)
    rna_df = pd.DataFrame({"time_min": time_min, "total_rna_mass_fg": rna_mass_data})
    rna_csv_path = os.path.join(csv_dir, "total_rna_mass_timeseries.csv")
    rna_df.to_csv(rna_csv_path, index=False)
    print(f"Saved RNA mass data to {rna_csv_path}")

# Plot 2: Individual small RNAs from bulk data
if small_rnas_bulk:
    # Select up to 8 small RNAs for plotting
    srnas_to_plot = small_rnas_bulk[:8]

    plt.figure(figsize=(14, 8))

    for i, srna in enumerate(srnas_to_plot):
        idx = bulk_molecule_ids.index(srna)
        trajectory = bulk_state_mtx[:, idx]

        # Create short label
        if "[" in srna:
            label = srna.split("[")[0]
        else:
            label = srna

        # Remove common suffixes for cleaner labels
        if label.endswith("_RNA") or label.endswith("-RNA"):
            label = label[:-4]

        plt.plot(time_min, trajectory, linewidth=2, label=label)

        # Save individual CSV
        csv_dir = "scripts/csv"
        os.makedirs(csv_dir, exist_ok=True)
        srna_df = pd.DataFrame({"time_min": time_min, "molecule_count": trajectory})
        safe_filename = srna.replace("[", "_").replace("]", "").replace("-", "_")
        srna_csv_path = os.path.join(
            csv_dir, f"small_rna_{safe_filename}_timeseries.csv"
        )
        srna_df.to_csv(srna_csv_path, index=False)
        print(f"Saved {srna} time series to {srna_csv_path}")

    plt.xlabel("Time (min)", fontsize=12)
    plt.ylabel("Molecule Count", fontsize=12)
    plt.title("Small RNA Dynamics (Individual molecules from bulk)", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
    plt.tight_layout()

    small_rna_plot_path = os.path.join(plots_dir, "small_rna_individual_counts.png")
    plt.savefig(small_rna_plot_path, dpi=300)
    print(f"Saved small RNA individual counts plot to {small_rna_plot_path}")

# Plot 3: Available mass data comparison
if (
    "listeners__mass__protein_mass" in db_data.columns
    and "listeners__mass__dna_mass" in db_data.columns
):
    plt.figure(figsize=(12, 8))

    protein_mass = db_data["listeners__mass__protein_mass"].tolist()
    dna_mass = db_data["listeners__mass__dna_mass"].tolist()

    plt.subplot(2, 1, 1)
    plt.plot(
        time_min, protein_mass, linewidth=2.5, label="Protein mass", color=COLORS[2]
    )
    plt.plot(time_min, rna_mass_data, linewidth=2.5, label="RNA mass", color=COLORS[1])
    plt.plot(time_min, dna_mass, linewidth=2.5, label="DNA mass", color=COLORS[3])
    plt.xlabel("Time (min)", fontsize=12)
    plt.ylabel("Mass (fg)", fontsize=12)
    plt.title("Cellular Mass Components", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()

    # Calculate relative proportions
    plt.subplot(2, 1, 2)
    total_mass = np.array(protein_mass) + np.array(rna_mass_data) + np.array(dna_mass)
    protein_fraction = np.array(protein_mass) / total_mass * 100
    rna_fraction = np.array(rna_mass_data) / total_mass * 100
    dna_fraction = np.array(dna_mass) / total_mass * 100

    plt.plot(
        time_min, protein_fraction, linewidth=2.5, label="Protein %", color=COLORS[2]
    )
    plt.plot(time_min, rna_fraction, linewidth=2.5, label="RNA %", color=COLORS[1])
    plt.plot(time_min, dna_fraction, linewidth=2.5, label="DNA %", color=COLORS[3])
    plt.xlabel("Time (min)", fontsize=12)
    plt.ylabel("Percentage of total mass", fontsize=12)
    plt.title("Mass Component Fractions", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()

    plt.tight_layout()

    mass_comparison_plot_path = os.path.join(plots_dir, "cellular_mass_comparison.png")
    plt.savefig(mass_comparison_plot_path, dpi=300)
    print(f"Saved cellular mass comparison plot to {mass_comparison_plot_path}")

# Plot 4: Log scale plot for small RNAs if any were found
if small_rnas_bulk:
    srnas_to_plot = small_rnas_bulk[:6]  # Plot fewer for clarity

    plt.figure(figsize=(14, 8))

    for srna in srnas_to_plot:
        idx = bulk_molecule_ids.index(srna)
        trajectory = bulk_state_mtx[:, idx]

        # Create short label
        if "[" in srna:
            label = srna.split("[")[0]
        else:
            label = srna

        if label.endswith("_RNA") or label.endswith("-RNA"):
            label = label[:-4]

        # Add small value to avoid log(0)
        plt.plot(time_min, trajectory + 1e-10, linewidth=2, label=label)

    plt.xlabel("Time (min)", fontsize=12)
    plt.ylabel("Molecule Count (log scale)", fontsize=12)
    plt.title("Small RNA Dynamics (Log Scale)", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.yscale("log")
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
    plt.tight_layout()

    small_rna_log_plot_path = os.path.join(plots_dir, "small_rna_log_scale.png")
    plt.savefig(small_rna_log_plot_path, dpi=300)
    print(f"Saved small RNA log scale plot to {small_rna_log_plot_path}")

# Summary information
print("\n=== SUMMARY ===")
print(f"Found {len(small_rnas_bulk)} small RNAs in bulk data")
print(f"Found {len(misc_rnas_bulk)} miscellaneous RNAs in bulk data")
print(
    f"RNA mass data available: {'Yes' if any(val > 0 for val in rna_mass_data) else 'No'}"
)

if small_rnas_bulk:
    print("\nSmall RNAs found in simulation:")
    for srna in small_rnas_bulk[:10]:  # Show first 10
        print(f"  - {srna}")

if misc_rnas_bulk:
    print("\nMiscellaneous RNAs found in simulation:")
    for misc_rna in misc_rnas_bulk[:10]:  # Show first 10
        print(f"  - {misc_rna}")

print(f"\nAll plots saved to: {plots_dir}")
print("All CSV files saved to: scripts/csv")
