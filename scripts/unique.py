
import os
import glob
import duckdb
import numpy as np
import pandas as pd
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
def build_history_glob(sim_data_path: str, exp_id: str, var: int, seed: int, gen: int) -> str:
    """
    Build a robust glob to the parquet history files based on the sim_data path structure:
    .../out/<experiment_id>/{parca|history}/...
    """
    # sim_data_default is .../out/<exp_id>/parca/kb/simData.cPickle
    # We want .../out/<exp_id>/history/experiment_id=<exp_id>/variant=<var>/lineage_seed=<seed>/generation=<gen>/agent_id=*/*.pq
    parca_kb_dir = os.path.dirname(sim_data_path)                 # .../out/<exp_id>/parca/kb
    parca_dir = os.path.dirname(parca_kb_dir)                     # .../out/<exp_id>/parca
    out_exp_dir = os.path.dirname(parca_dir)                      # .../out/<exp_id>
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
unique_molecule_ids = sim_data.internal_state.unique_molecule.unique_molecule_masses["id"].tolist()

print(f"\nTotal number of unique molecules: {len(unique_molecule_ids)}")
print("\nFirst 20 unique molecules:")
for i, molecule in enumerate(unique_molecule_ids[:20]):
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

print(f"Found {len(matching_files)} parquet files. Example:\n  {matching_files[0]}")

# ---------------------------
# DuckDB query
# ---------------------------
con = duckdb.connect()

# Discover available columns in the parquet files
try:
    cols_df = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{parquet_glob}')"
    ).fetchdf()
except duckdb.IOException as e:
    # This can happen if glob is empty or inaccessible; we already checked files,
    # so re-raise with context.
    raise RuntimeError(
        f"DuckDB failed to read parquet files. Pattern: {parquet_glob}"
    ) from e

available_cols = cols_df["column_name"].tolist()

# Find all unique molecule count columns
unique_prefix = "listeners__unique_molecule_counts__"
unique_cols = [c for c in available_cols if c.startswith(unique_prefix)]

if not unique_cols:
    print("No unique molecule columns found.")
    print("Searched for columns starting with:", unique_prefix)
    # Show a small sample of columns to guide debugging
    sample_cols = available_cols[:50]
    print("Sample of available columns:", sample_cols)
else:
    # Build query to get time + all unique molecule columns
    select_cols = ", ".join(["time"] + unique_cols)
    query = f"""
        SELECT {select_cols}
        FROM read_parquet('{parquet_glob}')
        ORDER BY time
    """
    df = con.execute(query).fetchdf()
    print(f"Loaded {df.shape[0]} rows with {len(unique_cols)} unique molecule columns.")

    # Convert time to minutes
    df["Time (min)"] = (df["time"] - df["time"].min()) / 60.0

    # Plot absolute counts
    plt.figure(figsize=(14, 8))
    for col in unique_cols:
        label = col.replace(unique_prefix, "")
        plt.plot(df["Time (min)"], df[col], label=label)
    plt.xlabel("Time (min)")
    plt.ylabel("Count")
    plt.title("Unique Molecule Counts (absolute)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    abs_path = os.path.join(plots_dir, "unique_molecules_absolute.png")
    plt.savefig(abs_path, dpi=300)
    print(f"Saved: {abs_path}")

    # Plot normalized counts (to first nonzero or first value)
    plt.figure(figsize=(14, 8))
    for col in unique_cols:
        y = df[col].to_numpy().astype(float)
        baseline = y[0] if y[0] != 0 else (y[y != 0][0] if np.any(y != 0) else 1.0)
        label = col.replace(unique_prefix, "")
        plt.plot(df["Time (min)"], y / baseline, label=label)
    plt.xlabel("Time (min)")
    plt.ylabel("Normalized Count")
    plt.title("Unique Molecule Counts (normalized)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    norm_path = os.path.join(plots_dir, "unique_molecules_normalized.png")
    plt.savefig(norm_path, dpi=300)
    print(f"Saved: {norm_path}")

    plt.show()