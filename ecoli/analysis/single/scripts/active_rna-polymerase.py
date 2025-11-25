import os
import glob
import duckdb
import numpy as np
import matplotlib.pyplot as plt

# Loading Simdata to obtain the unique molecule labels
from ecoli.library.sim_data import LoadSimData
from cycler import cycler

# ---------------------------
# Configuration
# ---------------------------
plots_dir = "out/plots"
os.makedirs(plots_dir, exist_ok=True)

# Path to your simulation data (already correct for your machine)
sim_data_default = "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/parca/kb/simData.cPickle"

# Run parameters (adjust if needed)
experiment_id = "test_installation"
variant = 0
lineage_seed = 0
generation = 1


# ---------------------------
# Utilities
# ---------------------------
def build_history_glob(
        sim_data_path: str, exp_id: str, var: int, seed: int, gen: int
) -> str:
    """
    Build a robust glob to the parquet history files based on the sim_data path structure:
    .../out/<experiment_id>/{parca|history}/...
    """

    parca_kb_dir = os.path.dirname(sim_data_path)  # .../out/<exp_id>/parca/kb
    parca_dir = os.path.dirname(parca_kb_dir)  # .../out/<exp_id>/parca
    out_exp_dir = os.path.dirname(parca_dir)  # .../out/<exp_id>
    history_dir = os.path.join(
        out_exp_dir,
        "history",
        f"experiment_id={exp_id}",
        f"variant={var}",
        f"lineage_seed={seed}",
        f"generation={gen}",
    )
    # Agent subdirs (e.g., agent_id=0) contain parquet files
    parquet_glob = os.path.join(history_dir, "agent_id=*/*.pq")
    return parquet_glob


def ensure_files_exist(glob_pattern: str) -> list[str]:
    files = sorted(glob.glob(glob_pattern))
    return files


# ---------------------------
# Load sim data for labels
# ---------------------------
sim_data = LoadSimData(sim_data_default).sim_data
unique_molecule_ids = sim_data.internal_state.unique_molecule.unique_molecule_masses[
    "id"
].tolist()

print(f"\nTotal number of unique molecules: {len(unique_molecule_ids)}")
print("\nAvailable unique molecule types:")
for i, molecule in enumerate(unique_molecule_ids):
    print(f"{i + 1}. {molecule}")

# ---------------------------
# Plot styling
# ---------------------------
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
COLORS = ["#%02x%02x%02x" % (c[0], c[1], c[2]) for c in COLORS_256]
plt.rcParams["axes.prop_cycle"] = cycler(color=COLORS)

# ---------------------------
# Build parquet glob safely
# ---------------------------
parquet_glob = build_history_glob(
    sim_data_default, experiment_id, variant, lineage_seed, generation
)
matching_files = ensure_files_exist(parquet_glob)

if not matching_files:
    raise FileNotFoundError(
        "No Parquet files found for the given run parameters.\n"
        f"Searched pattern:\n  {parquet_glob}\n"
        "Please verify:\n"
        f"- experiment_id={experiment_id}\n"
        f"- variant={variant}\n"
        f"- lineage_seed={lineage_seed}\n"
        f"- generation={generation}\n"
        "and that your simulation produced history parquet files."
    )

print(f"\nFound {len(matching_files)} parquet files. Example:\n  {matching_files[0]}")

# ---------------------------
# DuckDB query for active RNAP only
# ---------------------------
con = duckdb.connect()

# Query specifically for active_RNAP
query = f"""
    SELECT time, listeners__unique_molecule_counts__active_RNAP
    FROM read_parquet('{parquet_glob}')
    ORDER BY time
"""

try:
    df = con.execute(query).fetchdf()
    print(f"\nLoaded {df.shape[0]} time points with active_RNAP counts.")

    # Convert time to minutes
    df["Time (min)"] = (df["time"] - df["time"].min()) / 60.0

    # Plot active RNAP count over time
    plt.figure(figsize=(10, 6))
    plt.plot(df["Time (min)"], df["listeners__unique_molecule_counts__active_RNAP"],
             linewidth=2, color=COLORS[0])
    plt.xlabel("Time (min)", fontsize=12)
    plt.ylabel("Active RNA Polymerase Count", fontsize=12)
    plt.title("Active RNA Polymerase Dynamics", fontsize=14, fontweight='bold')
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    # Save plot
    rnap_path = os.path.join(plots_dir, "active_RNAP.png")
    plt.savefig(rnap_path, dpi=300)
    print(f"Saved: {rnap_path}")

    # Also create normalized plot
    plt.figure(figsize=(10, 6))
    rnap_counts = df["listeners__unique_molecule_counts__active_RNAP"].to_numpy()
    baseline = rnap_counts[0] if rnap_counts[0] != 0 else 1.0
    plt.plot(df["Time (min)"], rnap_counts / baseline,
             linewidth=2, color=COLORS[1])
    plt.xlabel("Time (min)", fontsize=12)
    plt.ylabel("Normalized Active RNAP Count", fontsize=12)
    plt.title("Active RNA Polymerase Dynamics (Normalized)", fontsize=14, fontweight='bold')
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    # Save normalized plot
    rnap_norm_path = os.path.join(plots_dir, "active_RNAP_normalized.png")
    plt.savefig(rnap_norm_path, dpi=300)
    print(f"Saved: {rnap_norm_path}")

    plt.show()

except Exception as e:
    print(f"Error querying active_RNAP: {e}")
    print("\nTrying to discover available unique molecule columns...")

    cols_df = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{parquet_glob}')"
    ).fetchdf()
    available_cols = cols_df["column_name"].tolist()
    unique_prefix = "listeners__unique_molecule_counts__"
    unique_cols = [c for c in available_cols if c.startswith(unique_prefix)]

    print(f"\nAvailable unique molecule columns ({len(unique_cols)}):")
    for col in unique_cols:
        print(f"  - {col}")