import os
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from cycler import cycler
from ecoli.library.sim_data import LoadSimData

# ============================================================================
# Configuration
# ============================================================================

# Experiment paths
EXPERIMENT_ID = "stationary_phase_transcript_initiation"
HISTORY_PATH = f"out/{EXPERIMENT_ID}/history/experiment_id={EXPERIMENT_ID}/variant=0/lineage_seed=0/generation=1"
SIM_DATA_PATH = "out/test_installation/parca/kb/simData.cPickle"
OUTPUT_DIR = "out/plots/stationary_phase_analysis"

# Color palette
COLORS_256 = [
    [228, 26, 28], [55, 126, 184], [77, 175, 74], [152, 78, 163],
    [255, 127, 0], [255, 255, 51], [166, 86, 40], [247, 129, 191],
]
COLORS = ["#%02x%02x%02x" % (c[0], c[1], c[2]) for c in COLORS_256]

# ============================================================================
# Data Loading
# ============================================================================

print("=" * 80)
print("Stationary Phase Transcript Initiation Analysis")
print("=" * 80)

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load simulation data
print(f"\n[1/5] Loading simulation data from: {SIM_DATA_PATH}")
try:
    sim_data = LoadSimData(SIM_DATA_PATH).sim_data
    bulk_molecule_ids = sim_data.internal_state.bulk_molecules.bulk_data["id"].tolist()
    print(f"✓ Loaded {len(bulk_molecule_ids)} bulk molecule IDs")
except Exception as e:
    print(f"✗ Error loading simulation data: {e}")
    raise

# Load parquet data
print(f"\n[2/5] Loading parquet data from: {HISTORY_PATH}")
query = f"""
    SELECT time, Bulk, Listeners
    FROM read_parquet('{HISTORY_PATH}/agent_id=*/*.pq')
    ORDER BY time
"""

try:
    data = duckdb.sql(query).df()
    print(f"✓ Loaded {len(data)} time points")

    # Extract data
    bulk_matrix = np.stack(data["Bulk"].values)
    time_min = data["time"].values / 60
    time_hours = time_min / 60

    print(f"  - Time range: {time_min[0]:.2f} to {time_min[-1]:.2f} minutes")
    print(f"  - Bulk matrix shape: {bulk_matrix.shape}")
except Exception as e:
    print(f"✗ Error loading parquet data: {e}")
    print("  Please ensure the experiment has been run and data exists at the specified path.")
    raise

# ============================================================================
# Molecule Selection - Stationary Phase Markers
# ============================================================================

print("\n[3/5] Identifying stationary phase molecules...")

# Key molecules for stationary phase analysis
stationary_phase_molecules = {
    "ppGpp": "GUANOSINE-5DP-3DP[c]",  # ppGpp - stringent response signal
    "RpoS": "RPOS-MONOMER[c]",  # RpoS sigma factor
    "SpoT": "SPOT-MONOMER[c]",  # SpoT - ppGpp synthetase/hydrolase
    "OxyS RNA": "OXYS-RNA[c]",  # OxyS small RNA
    "6S RNA": "6S-RNA[c]",  # 6S RNA - binds RNAP
    "RprA RNA": "RPRA-RNA[c]",  # RprA small RNA
    "SraJ RNA": "SRAJ-RNA[c]",  # SraJ small RNA
    "DksA": "DKSA-MONOMER[c]",  # DksA - transcription regulator
}

# Additional RNA polymerase related molecules
rnap_molecules = {
    "Core RNAP": "CPLX0-3953[c]",  # Core RNA polymerase
    "RNAP-RpoS": "CPLX0-3962[c]",  # RNA polymerase with RpoS
    "RNAP-RpoD": "CPLX0-3961[c]",  # RNA polymerase with RpoD (sigma70)
}

# Combine all target molecules
target_molecules = {**stationary_phase_molecules, **rnap_molecules}

# Check which molecules exist in the simulation
existing_molecules = {}
missing_molecules = []

for name, mol_id in target_molecules.items():
    if mol_id in bulk_molecule_ids:
        existing_molecules[name] = mol_id
    else:
        missing_molecules.append(f"{name} ({mol_id})")

print(f"✓ Found {len(existing_molecules)}/{len(target_molecules)} target molecules")
if existing_molecules:
    print("  Existing molecules:")
    for name in existing_molecules.keys():
        print(f"    - {name}")

if missing_molecules:
    print("  Missing molecules:")
    for mol in missing_molecules[:5]:  # Show first 5
        print(f"    - {mol}")
    if len(missing_molecules) > 5:
        print(f"    ... and {len(missing_molecules) - 5} more")

# If no target molecules found, use first 8 molecules as fallback
if not existing_molecules:
    print("\n  Using fallback molecules for analysis:")
    existing_molecules = {bulk_molecule_ids[i]: bulk_molecule_ids[i]
                          for i in range(min(8, len(bulk_molecule_ids)))}
    for name in list(existing_molecules.keys())[:5]:
        print(f"    - {name}")

# ============================================================================
# Data Extraction and Normalization
# ============================================================================

print("\n[4/5] Extracting time series data...")

# Create dataframe for analysis
df = pd.DataFrame({"Time (min)": time_min, "Time (hours)": time_hours})

# Extract trajectories
trajectories = {}
for name, mol_id in existing_molecules.items():
    try:
        idx = bulk_molecule_ids.index(mol_id)
        trajectory = bulk_matrix[:, idx]
        df[name] = trajectory

        # Normalized trajectory
        if trajectory[0] != 0:
            df[f"{name} (normalized)"] = trajectory / trajectory[0]
        else:
            df[f"{name} (normalized)"] = trajectory

        trajectories[name] = trajectory
        print(f"  ✓ {name}: range [{trajectory.min():.0f}, {trajectory.max():.0f}]")
    except Exception as e:
        print(f"  ✗ Error processing {name}: {e}")

# ============================================================================
# Visualization
# ============================================================================

print("\n[5/5] Generating plots...")

plt.rcParams["axes.prop_cycle"] = cycler(color=COLORS)
plt.rcParams['font.size'] = 10

# ----------------------
# Figure 1: Overview with multiple subplots
# ----------------------
fig = plt.figure(figsize=(16, 12))
gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)

# Plot 1: All molecules - absolute counts
ax1 = fig.add_subplot(gs[0, :])
for name in trajectories.keys():
    ax1.plot(time_min, df[name], label=name, linewidth=2, alpha=0.8)
ax1.set_xlabel("Time (min)", fontsize=12)
ax1.set_ylabel("Molecule Count", fontsize=12)
ax1.set_title("Stationary Phase Molecules - Absolute Counts", fontsize=14, fontweight='bold')
ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
ax1.grid(True, alpha=0.3, linestyle='--')

# Plot 2: Normalized trajectories
ax2 = fig.add_subplot(gs[1, :])
for name in trajectories.keys():
    ax2.plot(time_min, df[f"{name} (normalized)"], label=name, linewidth=2, alpha=0.8)
ax2.set_xlabel("Time (min)", fontsize=12)
ax2.set_ylabel("Normalized Abundance (fold change)", fontsize=12)
ax2.set_title("Stationary Phase Molecules - Normalized to Initial Value", fontsize=14, fontweight='bold')
ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.axhline(y=1, color='gray', linestyle='--', alpha=0.5)

# Plot 3: ppGpp dynamics (if available)
ax3 = fig.add_subplot(gs[2, 0])
if "ppGpp" in trajectories:
    ax3.plot(time_min, trajectories["ppGpp"], color=COLORS[0], linewidth=2.5)
    ax3.set_xlabel("Time (min)", fontsize=12)
    ax3.set_ylabel("ppGpp Count", fontsize=12)
    ax3.set_title("ppGpp Dynamics (Stringent Response)", fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.fill_between(time_min, trajectories["ppGpp"], alpha=0.3, color=COLORS[0])
else:
    ax3.text(0.5, 0.5, 'ppGpp data not available',
             ha='center', va='center', transform=ax3.transAxes, fontsize=12)
    ax3.set_title("ppGpp Dynamics", fontsize=12, fontweight='bold')

# Plot 4: RpoS dynamics (if available)
ax4 = fig.add_subplot(gs[2, 1])
if "RpoS" in trajectories:
    ax4.plot(time_min, trajectories["RpoS"], color=COLORS[1], linewidth=2.5)
    ax4.set_xlabel("Time (min)", fontsize=12)
    ax4.set_ylabel("RpoS Monomer Count", fontsize=12)
    ax4.set_title("RpoS Sigma Factor Dynamics", fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.fill_between(time_min, trajectories["RpoS"], alpha=0.3, color=COLORS[1])
else:
    ax4.text(0.5, 0.5, 'RpoS data not available',
             ha='center', va='center', transform=ax4.transAxes, fontsize=12)
    ax4.set_title("RpoS Dynamics", fontsize=12, fontweight='bold')

plt.savefig(os.path.join(OUTPUT_DIR, "stationary_phase_overview.png"),
            dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: stationary_phase_overview.png")

# ----------------------
# Figure 2: Small RNA dynamics
# ----------------------
small_rnas = {k: v for k, v in trajectories.items() if 'RNA' in k}
if small_rnas:
    fig2, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Absolute counts
    for name in small_rnas.keys():
        axes[0].plot(time_min, df[name], label=name, linewidth=2, marker='o',
                     markersize=3, markevery=max(1, len(time_min) // 20))
    axes[0].set_xlabel("Time (min)", fontsize=12)
    axes[0].set_ylabel("RNA Count", fontsize=12)
    axes[0].set_title("Small RNA Dynamics - Absolute Counts", fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3, linestyle='--')

    # Normalized
    for name in small_rnas.keys():
        axes[1].plot(time_min, df[f"{name} (normalized)"], label=name, linewidth=2,
                     marker='o', markersize=3, markevery=max(1, len(time_min) // 20))
    axes[1].set_xlabel("Time (min)", fontsize=12)
    axes[1].set_ylabel("Normalized Abundance", fontsize=12)
    axes[1].set_title("Small RNA Dynamics - Normalized", fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].axhline(y=1, color='gray', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "small_rna_dynamics.png"),
                dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: small_rna_dynamics.png")
    plt.close()

# ----------------------
# Figure 3: Statistical summary
# ----------------------
fig3, ax = plt.subplots(figsize=(12, 8))

# Calculate statistics
stats_data = []
for name in trajectories.keys():
    traj = trajectories[name]
    stats_data.append({
        'Molecule': name,
        'Initial': traj[0],
        'Final': traj[-1],
        'Max': traj.max(),
        'Mean': traj.mean(),
        'Fold Change': traj[-1] / traj[0] if traj[0] != 0 else 0
    })

stats_df = pd.DataFrame(stats_data)
stats_df = stats_df.sort_values('Fold Change', ascending=False)

# Create bar plot of fold changes
colors_for_bars = [COLORS[i % len(COLORS)] for i in range(len(stats_df))]
bars = ax.barh(stats_df['Molecule'], stats_df['Fold Change'], color=colors_for_bars, alpha=0.7)
ax.set_xlabel("Fold Change (Final/Initial)", fontsize=12)
ax.set_title("Molecule Abundance Changes During Simulation", fontsize=14, fontweight='bold')
ax.axvline(x=1, color='red', linestyle='--', linewidth=2, alpha=0.7, label='No change')
ax.legend()
ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fold_change_summary.png"),
            dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: fold_change_summary.png")
plt.close()

# ============================================================================
# Save Data
# ============================================================================

# Save time series data
csv_path = os.path.join(OUTPUT_DIR, "time_series_data.csv")
df.to_csv(csv_path, index=False)
print(f"  ✓ Saved: time_series_data.csv")

# Save statistics
stats_csv_path = os.path.join(OUTPUT_DIR, "molecule_statistics.csv")
stats_df.to_csv(stats_csv_path, index=False)
print(f"  ✓ Saved: molecule_statistics.csv")

# ============================================================================
# Summary Report
# ============================================================================

print("\n" + "=" * 80)
print("Analysis Complete!")
print("=" * 80)
print(f"\nResults saved to: {OUTPUT_DIR}/")
print(f"\nSimulation Summary:")
print(f"  - Duration: {time_min[-1]:.2f} minutes ({time_hours[-1]:.2f} hours)")
print(f"  - Time points: {len(time_min)}")
print(f"  - Molecules analyzed: {len(trajectories)}")

print(f"\nTop 3 molecules by fold change:")
for i, row in stats_df.head(3).iterrows():
    print(f"  {i + 1}. {row['Molecule']}: {row['Fold Change']:.2f}x")

print("\nGenerated files:")
print(f"  - stationary_phase_overview.png")
if small_rnas:
    print(f"  - small_rna_dynamics.png")
print(f"  - fold_change_summary.png")
print(f"  - time_series_data.csv")
print(f"  - molecule_statistics.csv")

print("\n" + "=" * 80)
