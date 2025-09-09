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

print("Loading simulation data...")
sim_data = LoadSimData(sim_data_default).sim_data
bulk_molecule_ids = sim_data.internal_state.bulk_molecules.bulk_data["id"].tolist()

# List of known monomers regulated by small RNAs in E. coli
# These are proteins commonly regulated by sRNAs in real E. coli
srna_regulated_monomers = [
    # OmpA, OmpC, OmpF - outer membrane proteins regulated by multiple sRNAs
    "OMPA-MONOMER",
    "OMPC-MONOMER",
    "OMPF-MONOMER",
    # RpoS - stationary phase sigma factor regulated by DsrA, RprA, ArcZ
    "COLI-K12-RPOS-MONOMER",
    "RPOS-MONOMER",
    "EG10510-MONOMER",
    # Hfq - RNA chaperone that facilitates sRNA-mRNA interactions
    "HFQ-MONOMER",
    "EG11299-MONOMER",
    # CsgD - biofilm regulator controlled by OmrA/OmrB
    "CSGD-MONOMER",
    "EG13807-MONOMER",
    # FhlA - formate metabolism regulator controlled by OxyS
    "FHLA-MONOMER",
    "EG10284-MONOMER",
    # SodB - superoxide dismutase regulated by RyhB
    "SODB-MONOMER",
    "EG10646-MONOMER",
    # FtsZ - cell division protein regulated by multiple sRNAs
    "FTSZ-MONOMER",
    "EG10347-MONOMER",
    # LuxS - quorum sensing regulated by multiple sRNAs
    "LUXS-MONOMER",
    "EG11326-MONOMER",
    # PhoP - part of two-component system regulated by MicA
    "PHOP-MONOMER",
    "EG10775-MONOMER",
]

# Look for these monomers in the simulation
print("Looking for small RNA-regulated monomers in simulation...")
monomers_to_plot = []

for monomer_base in srna_regulated_monomers:
    # Try with different compartments
    for compartment in ["c", "p", "i", "m", "o"]:
        monomer_id = f"{monomer_base}[{compartment}]"
        if monomer_id in bulk_molecule_ids:
            monomers_to_plot.append(monomer_id)
            print(f"Found {monomer_id} in simulation")
            break

    # Try without compartment
    if monomer_base in bulk_molecule_ids:
        monomers_to_plot.append(monomer_base)
        print(f"Found {monomer_base} in simulation (no compartment)")

# If we haven't found enough specific monomers, look for any monomers
if len(monomers_to_plot) < 5:
    print("Looking for any monomers in the simulation...")
    all_monomers = [mol for mol in bulk_molecule_ids if "MONOMER" in mol]

    # Randomly select up to 10 monomers if we need more
    if all_monomers:
        random.seed(42)  # For reproducibility
        additional_monomers = random.sample(all_monomers, min(10, len(all_monomers)))
        for monomer in additional_monomers:
            if monomer not in monomers_to_plot:
                monomers_to_plot.append(monomer)
                print(f"Added monomer: {monomer}")
                if len(monomers_to_plot) >= 10:
                    break

print(f"Selected {len(monomers_to_plot)} monomers for plotting")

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
monomer_df = pd.DataFrame({"Time (min)": time_min})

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

# Add monomer data to dataframe
for monomer in monomers_to_plot:
    if monomer in bulk_molecule_ids:
        idx = bulk_molecule_ids.index(monomer)
        trajectory = bulk_state_mtx[:, idx]

        # Add to plotting dataframe with proper handling of zero initial values
        if trajectory[0] != 0:
            monomer_df[monomer] = trajectory / trajectory[0]  # Normalize
        else:
            monomer_df[monomer] = trajectory
        print(f"Added {monomer} to plot dataframe")

        # Save to CSV
        csv_dir = "scripts/csv"
        os.makedirs(csv_dir, exist_ok=True)

        monomer_timeseries = pd.DataFrame(
            {"time_min": time_min, "molecule_count": trajectory}
        )

        safe_filename = monomer.replace("[", "_").replace("]", "").replace("-", "_")
        monomer_csv_path = os.path.join(csv_dir, f"{safe_filename}_timeseries.csv")
        monomer_timeseries.to_csv(monomer_csv_path, index=False)
        print(f"Saved {monomer} time series to {monomer_csv_path}")

# Set plot style
plt.rcParams["axes.prop_cycle"] = cycler(color=COLORS)

# Create normalized plot
plt.figure(figsize=(14, 8))
for monomer in monomers_to_plot:
    if monomer in monomer_df.columns:
        # Get a short label for the plot legend
        if "[" in monomer:
            base_id = monomer.split("[")[0]
        else:
            base_id = monomer

        # Further simplify by removing common suffixes
        if "-MONOMER" in base_id:
            base_id = base_id.replace("-MONOMER", "")

        plt.plot(
            monomer_df["Time (min)"], monomer_df[monomer], label=base_id, linewidth=2
        )

plt.xlabel("Time (min)", fontsize=12)
plt.ylabel("Normalized Abundance", fontsize=12)
plt.title("Small RNA-Regulated Monomer Dynamics (normalized)", fontsize=14)
plt.grid(True, linestyle="--", alpha=0.7)
plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
plt.tight_layout()

normalized_plot_path = os.path.join(plots_dir, "srna_regulated_monomers_normalized.png")
plt.savefig(normalized_plot_path, dpi=300)
print(f"Saved normalized monomer plot to {normalized_plot_path}")

# Create absolute values plot
plt.figure(figsize=(14, 8))
for monomer in monomers_to_plot:
    if monomer in bulk_molecule_ids:
        idx = bulk_molecule_ids.index(monomer)

        # Get a short label for the plot legend
        if "[" in monomer:
            base_id = monomer.split("[")[0]
        else:
            base_id = monomer

        # Further simplify by removing common suffixes
        if "-MONOMER" in base_id:
            base_id = base_id.replace("-MONOMER", "")

        plt.plot(
            monomer_df["Time (min)"], bulk_state_mtx[:, idx], label=base_id, linewidth=2
        )

plt.xlabel("Time (min)", fontsize=12)
plt.ylabel("Molecule Count", fontsize=12)
plt.title("Small RNA-Regulated Monomer Dynamics (absolute counts)", fontsize=14)
plt.grid(True, linestyle="--", alpha=0.7)
plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
plt.tight_layout()

absolute_plot_path = os.path.join(plots_dir, "srna_regulated_monomers_absolute.png")
plt.savefig(absolute_plot_path, dpi=300)
print(f"Saved absolute monomer plot to {absolute_plot_path}")

# Create log scale plot
plt.figure(figsize=(14, 8))
for monomer in monomers_to_plot:
    if monomer in bulk_molecule_ids:
        idx = bulk_molecule_ids.index(monomer)
        values = bulk_state_mtx[:, idx]

        # Get a short label for the plot legend
        if "[" in monomer:
            base_id = monomer.split("[")[0]
        else:
            base_id = monomer

        # Further simplify by removing common suffixes
        if "-MONOMER" in base_id:
            base_id = base_id.replace("-MONOMER", "")

        # Add small value to avoid log(0)
        plt.plot(monomer_df["Time (min)"], values + 1e-10, label=base_id, linewidth=2)

plt.xlabel("Time (min)", fontsize=12)
plt.ylabel("Molecule Count (log scale)", fontsize=12)
plt.title("Small RNA-Regulated Monomer Dynamics (log scale)", fontsize=14)
plt.grid(True, linestyle="--", alpha=0.7)
plt.yscale("log")
plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
plt.tight_layout()

log_plot_path = os.path.join(plots_dir, "srna_regulated_monomers_log.png")
plt.savefig(log_plot_path, dpi=300)
print(f"Saved log-scale monomer plot to {log_plot_path}")

# Create a comparison plot - sRNA vs target monomers
# Let's try to find some small RNAs first
print("\nLooking for small RNAs to include in comparison plot...")
small_rnas = []
for mol in bulk_molecule_ids:
    if ("_RNA" in mol or "-RNA" in mol) and "TRNA" not in mol and "RRNA" not in mol:
        small_rnas.append(mol)
        if len(small_rnas) >= 3:  # Get a few small RNAs
            break

if small_rnas and len(monomers_to_plot) >= 3:
    # Select a few molecules for the comparison plot to avoid overcrowding
    comparison_srnas = small_rnas[:3]
    comparison_monomers = monomers_to_plot[:3]

    plt.figure(figsize=(14, 8))

    # Plot sRNAs with solid lines
    for rna in comparison_srnas:
        if rna in bulk_molecule_ids:
            idx = bulk_molecule_ids.index(rna)
            values = bulk_state_mtx[:, idx]

            # Normalize
            if values[0] != 0:
                normalized_values = values / values[0]
            else:
                normalized_values = values

            # Create short label
            if "[" in rna:
                label = rna.split("[")[0]
            else:
                label = rna

            plt.plot(
                monomer_df["Time (min)"],
                normalized_values,
                label=f"{label} (sRNA)",
                linewidth=2.5,
            )

    # Plot monomers with dashed lines
    for monomer in comparison_monomers:
        if monomer in bulk_molecule_ids:
            idx = bulk_molecule_ids.index(monomer)
            values = bulk_state_mtx[:, idx]

            # Normalize
            if values[0] != 0:
                normalized_values = values / values[0]
            else:
                normalized_values = values

            # Create short label
            if "[" in monomer:
                label = monomer.split("[")[0]
            else:
                label = monomer

            if "-MONOMER" in label:
                label = label.replace("-MONOMER", "")

            plt.plot(
                monomer_df["Time (min)"],
                normalized_values,
                label=f"{label} (protein)",
                linewidth=2,
                linestyle="--",
            )

    plt.xlabel("Time (min)", fontsize=12)
    plt.ylabel("Normalized Abundance", fontsize=12)
    plt.title("Comparison of Small RNAs and Their Target Monomers", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
    plt.tight_layout()

    comparison_plot_path = os.path.join(plots_dir, "srna_monomer_comparison.png")
    plt.savefig(comparison_plot_path, dpi=300)
    print(f"Saved sRNA-monomer comparison plot to {comparison_plot_path}")

print(f"\nCompleted plotting monomer dynamics. Plot images are in: {plots_dir}")
