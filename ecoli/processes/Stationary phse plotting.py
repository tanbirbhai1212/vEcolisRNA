"""
Plotting script for Stationary Phase Transcript Initiation Analysis

This script creates comprehensive visualizations of stationary phase dynamics
including ppGpp, RpoS, sigma factor competition, and promoter activities.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from cycler import cycler
from vivarium.core.composition import simulate_process

from stationary_phase_transcript_initiation import (
    TranscriptInitiationRpoS,
    test_stationary_phase_transcript_initiation,
)

# Color palette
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


def run_simulation_and_plot(output_dir="out/stationary_phase_plots"):
    """
    Run the stationary phase simulation and generate comprehensive plots.

    Args:
        output_dir: Directory to save plot files
    """
    print("=" * 80)
    print("Stationary Phase Transcript Initiation - Visualization")
    print("=" * 80)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Run simulation
    print("\n[1/3] Running simulation...")

    def make_elongation_rates(random, base, time_step, variable_elongation=False):
        size = 9
        lengths = time_step * np.full(size, base, dtype=np.int64)
        return lengths.astype(np.int64)

    # Test configuration
    test_config = {
        "fracActiveRnapDict": {"minimal": 0.2},
        "rnaLengths": np.array([45, 450, 600, 700, 800, 900, 1200, 4000, 7000]),
        "rnaPolymeraseElongationRateDict": {"minimal": 50.0},
        "make_elongation_rates": make_elongation_rates,
        "basal_prob": np.array([1e-7, 1e-7, 1e-7, 1e-7, 1e-6, 1e-6, 1e-6, 1e-5, 1e-5]),
        "delta_prob": {
            "deltaV": [-1e-3, -1e-5, -1e-6, 1e-7, 1e-6, 1e-6, 1e-5],
            "deltaI": [0, 1, 2, 3, 4, 5, 6],
            "deltaJ": [0, 1, 2, 3, 0, 1, 2],
            "shape": (9, 4),
        },
        "rna_data": [],
        "idx_rRNA": np.array([0, 1, 2]),
        "idx_mRNA": np.array([3, 4, 5]),
        "idx_tRNA": np.array([6, 7, 8]),
        "idx_rprotein": np.array([3]),
        "idx_rnap": np.array([4]),
        "rnaSynthProbFractions": {"minimal": {"mRna": 0.25, "tRna": 0.6, "rRna": 0.15}},
        "rnaSynthProbRProtein": {"minimal": np.array([0.06])},
        "rnaSynthProbRnaPolymerase": {"minimal": np.array([0.04])},
        "replication_coordinate": np.array([0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]),
        "transcription_direction": np.array([True, True, True, False, False, True, False, False, True]),
        "inactive_RNAP": "APORNAP-CPLX[c]",
        "ppgpp": "GUANOSINE-5DP-3DP[c]",
        "rpos_id": "RPOS-MONOMER[c]",
        "rpod_id": "RPOD-MONOMER[c]",
        "spot_id": "SPOT-MONOMER[c]",
        "crl_id": "CRL-MONOMER[c]",
        "ppgpp_regulation": True,
        "stationary_phase_regulation": True,
        "sigma70_promoter_indices": [0, 1, 2, 3, 4],
        "sigmaS_promoter_indices": [5, 6, 7, 8],
        "spot_synthesis_rate": 100.0,
        "spot_degradation_rate": 50.0,
        "growth_rate_threshold": 0.5,
        "rpos_basal_synthesis": 1.0,
        "rpos_max_synthesis": 10.0,
        "ppgpp_K_rpos": 100.0,
        "ppgpp_hill_rpos": 2.0,
        "rpos_deg_exponential": 0.1,
        "rpos_deg_stationary": 0.01,
        "rpod_affinity": 1.0,
        "rpos_affinity": 0.3,
        "crl_boost_factor": 5.0,
        "seed": 0,
        "time_step": 2,
    }

    transcript_initiation = TranscriptInitiationRpoS(test_config)

    # Initial state
    initial_state = {
        "environment": {
            "media_id": "minimal",
            "nutrients": 500.0,
            "growth_rate": 0.3,  # Low growth rate to trigger stationary phase
        },
        "bulk": {
            "APORNAP-CPLX[c]": 1000,
            "GUANOSINE-5DP-3DP[c]": 10,
            "RPOS-MONOMER[c]": 50,
            "RPOD-MONOMER[c]": 1000,
            "SPOT-MONOMER[c]": 100,
            "CRL-MONOMER[c]": 20,
        },
        "listeners": {
            "mass": {"cell_mass": 1000, "dry_mass": 500},
            "ppgpp_conc": 0.0,
            "rpos_level": 50.0,
            "sigma_fractions": {},
        },
        "timestep": 2.0,
        "promoters": {},
        "boundary": {"volume": 1e-15},
        "global": {},
    }

    # Run simulation
    settings = {
        "initial_state": initial_state,
        "total_time": 600,
        "emit_step": 10,
    }

    print("  Running simulation for 600 seconds...")
    data = simulate_process(transcript_initiation, settings)
    print("  ✓ Simulation completed successfully!")

    # Step 2: Extract data
    print("\n[2/3] Extracting time series data...")

    # Extract time series
    time_points = sorted([t for t in data.keys() if isinstance(t, (int, float))])
    time_min = np.array(time_points) / 60

    # Extract ppGpp data
    ppgpp_conc = []
    for t in time_points:
        ppgpp_conc.append(data[t]["listeners"].get("ppgpp_conc", 0.0))
    ppgpp_conc = np.array(ppgpp_conc)

    # Extract RpoS data
    rpos_level = []
    for t in time_points:
        rpos_level.append(data[t]["listeners"].get("rpos_level", 0.0))
    rpos_level = np.array(rpos_level)

    # Extract sigma factor fractions
    sigma70_frac = []
    sigmaS_frac = []
    for t in time_points:
        sf = data[t]["listeners"].get("sigma_fractions", {})
        sigma70_frac.append(sf.get("sigma70", 1.0))
        sigmaS_frac.append(sf.get("sigmaS", 0.0))
    sigma70_frac = np.array(sigma70_frac)
    sigmaS_frac = np.array(sigmaS_frac)

    # Extract bulk molecule counts
    ppgpp_bulk = []
    rpos_bulk = []
    rpod_bulk = []
    spot_bulk = []
    crl_bulk = []

    for t in time_points:
        bulk = data[t]["bulk"]
        ppgpp_bulk.append(bulk.get("GUANOSINE-5DP-3DP[c]", 0))
        rpos_bulk.append(bulk.get("RPOS-MONOMER[c]", 0))
        rpod_bulk.append(bulk.get("RPOD-MONOMER[c]", 0))
        spot_bulk.append(bulk.get("SPOT-MONOMER[c]", 0))
        crl_bulk.append(bulk.get("CRL-MONOMER[c]", 0))

    ppgpp_bulk = np.array(ppgpp_bulk)
    rpos_bulk = np.array(rpos_bulk)
    rpod_bulk = np.array(rpod_bulk)
    spot_bulk = np.array(spot_bulk)
    crl_bulk = np.array(crl_bulk)

    print(f"  ✓ Extracted {len(time_points)} time points")
    print(f"    - Time range: 0 to {time_min[-1]:.2f} minutes")

    # Step 3: Generate plots
    print("\n[3/3] Generating plots...")

    plt.rcParams["axes.prop_cycle"] = cycler(color=COLORS)
    plt.rcParams['font.size'] = 10

    # ========================================================================
    # Figure 1: Comprehensive Overview (Main Figure)
    # ========================================================================
    fig1 = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, figure=fig1, hspace=0.35, wspace=0.3)

    # Plot 1: ppGpp Accumulation
    ax1 = fig1.add_subplot(gs[0, 0])
    ax1.plot(time_min, ppgpp_conc * 1e6, 'r-', linewidth=2.5, label='ppGpp')
    ax1.fill_between(time_min, ppgpp_conc * 1e6, alpha=0.3, color='red')
    ax1.set_xlabel("Time (min)", fontsize=11)
    ax1.set_ylabel("ppGpp Concentration (µM)", fontsize=11)
    ax1.set_title("ppGpp Accumulation (Stringent Response)", fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=10)

    # Plot 2: RpoS Upregulation
    ax2 = fig1.add_subplot(gs[0, 1])
    ax2.plot(time_min, rpos_level, 'b-', linewidth=2.5, label='RpoS')
    ax2.fill_between(time_min, rpos_level, alpha=0.3, color='blue')
    ax2.set_xlabel("Time (min)", fontsize=11)
    ax2.set_ylabel("RpoS Level (molecules)", fontsize=11)
    ax2.set_title("RpoS (σS) Upregulation", fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(fontsize=10)

    # Plot 3: Sigma Factor Competition
    ax3 = fig1.add_subplot(gs[1, :])
    ax3.plot(time_min, sigma70_frac, 'g-', linewidth=2.5, label='σ70 (RpoD) fraction', marker='o', markersize=4,
             markevery=5)
    ax3.plot(time_min, sigmaS_frac, 'm-', linewidth=2.5, label='σS (RpoS) fraction', marker='s', markersize=4,
             markevery=5)
    ax3.fill_between(time_min, sigma70_frac, alpha=0.2, color='green')
    ax3.fill_between(time_min, sigmaS_frac, alpha=0.2, color='magenta')
    ax3.set_xlabel("Time (min)", fontsize=11)
    ax3.set_ylabel("Sigma Factor Fraction", fontsize=11)
    ax3.set_title("Sigma Factor Competition for Core RNAP", fontsize=12, fontweight='bold')
    ax3.legend(fontsize=10, loc='best')
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.set_ylim(-0.05, 1.05)

    # Plot 4: Key Regulatory Proteins
    ax4 = fig1.add_subplot(gs[2, 0])
    ax4.plot(time_min, rpos_bulk, label='RpoS', linewidth=2, marker='o', markersize=3, markevery=5)
    ax4.plot(time_min, rpod_bulk, label='RpoD', linewidth=2, marker='s', markersize=3, markevery=5)
    ax4.plot(time_min, spot_bulk, label='SpoT', linewidth=2, marker='^', markersize=3, markevery=5)
    ax4.set_xlabel("Time (min)", fontsize=11)
    ax4.set_ylabel("Molecule Count", fontsize=11)
    ax4.set_title("Regulatory Protein Dynamics", fontsize=12, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, linestyle='--')

    # Plot 5: ppGpp and Crl
    ax5 = fig1.add_subplot(gs[2, 1])
    ax5_twin = ax5.twinx()

    line1 = ax5.plot(time_min, ppgpp_bulk, 'r-', linewidth=2.5, label='ppGpp', marker='o', markersize=3, markevery=5)
    line2 = ax5_twin.plot(time_min, crl_bulk, 'c-', linewidth=2.5, label='Crl', marker='s', markersize=3, markevery=5)

    ax5.set_xlabel("Time (min)", fontsize=11)
    ax5.set_ylabel("ppGpp Count", fontsize=11, color='red')
    ax5_twin.set_ylabel("Crl Count", fontsize=11, color='cyan')
    ax5.set_title("ppGpp and Crl (RpoS Stabilizer)", fontsize=12, fontweight='bold')
    ax5.tick_params(axis='y', labelcolor='red')
    ax5_twin.tick_params(axis='y', labelcolor='cyan')
    ax5.grid(True, alpha=0.3, linestyle='--')

    # Combined legend
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax5.legend(lines, labels, fontsize=10, loc='upper left')

    plt.suptitle("Stationary Phase Transcript Initiation - Comprehensive Analysis",
                 fontsize=16, fontweight='bold', y=0.995)

    plt.savefig(os.path.join(output_dir, "stationary_phase_overview.png"),
                dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: stationary_phase_overview.png")

    # ========================================================================
    # Figure 2: Detailed Dynamics
    # ========================================================================
    fig2, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ppGpp dynamics with gradient
    axes[0, 0].plot(time_min, ppgpp_conc * 1e6, 'r-', linewidth=3)
    axes[0, 0].fill_between(time_min, ppgpp_conc * 1e6, alpha=0.3, color='red')
    axes[0, 0].set_xlabel("Time (min)", fontsize=11)
    axes[0, 0].set_ylabel("ppGpp (µM)", fontsize=11)
    axes[0, 0].set_title("ppGpp Accumulation", fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)

    # RpoS/RpoD ratio
    ratio = rpos_bulk / (rpod_bulk + 1)  # Avoid division by zero
    axes[0, 1].plot(time_min, ratio, 'purple', linewidth=3)
    axes[0, 1].fill_between(time_min, ratio, alpha=0.3, color='purple')
    axes[0, 1].set_xlabel("Time (min)", fontsize=11)
    axes[0, 1].set_ylabel("RpoS/RpoD Ratio", fontsize=11)
    axes[0, 1].set_title("Sigma Factor Balance", fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    # Normalized trajectories
    molecules_to_plot = {
        'ppGpp': ppgpp_bulk,
        'RpoS': rpos_bulk,
        'RpoD': rpod_bulk,
        'SpoT': spot_bulk,
    }

    for name, traj in molecules_to_plot.items():
        if traj[0] != 0:
            axes[1, 0].plot(time_min, traj / traj[0], linewidth=2, label=name, marker='o', markersize=3, markevery=5)
        else:
            axes[1, 0].plot(time_min, traj, linewidth=2, label=name, marker='o', markersize=3, markevery=5)

    axes[1, 0].axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    axes[1, 0].set_xlabel("Time (min)", fontsize=11)
    axes[1, 0].set_ylabel("Fold Change", fontsize=11)
    axes[1, 0].set_title("Normalized Molecule Dynamics", fontsize=12, fontweight='bold')
    axes[1, 0].legend(fontsize=9)
    axes[1, 0].grid(True, alpha=0.3)

    # Sigma competition over time (stacked area)
    axes[1, 1].fill_between(time_min, 0, sigma70_frac, color='green', alpha=0.6, label='σ70')
    axes[1, 1].fill_between(time_min, sigma70_frac, sigma70_frac + sigmaS_frac,
                            color='magenta', alpha=0.6, label='σS')
    axes[1, 1].set_xlabel("Time (min)", fontsize=11)
    axes[1, 1].set_ylabel("Fraction", fontsize=11)
    axes[1, 1].set_title("Sigma Factor Distribution", fontsize=12, fontweight='bold')
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "detailed_dynamics.png"),
                dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: detailed_dynamics.png")
    plt.close()

    # ========================================================================
    # Figure 3: Summary Statistics
    # ========================================================================
    fig3, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Calculate fold changes
    fold_changes = {
        'ppGpp': ppgpp_bulk[-1] / ppgpp_bulk[0] if ppgpp_bulk[0] != 0 else 0,
        'RpoS': rpos_bulk[-1] / rpos_bulk[0] if rpos_bulk[0] != 0 else 0,
        'RpoD': rpod_bulk[-1] / rpod_bulk[0] if rpod_bulk[0] != 0 else 0,
        'SpoT': spot_bulk[-1] / spot_bulk[0] if spot_bulk[0] != 0 else 0,
        'Crl': crl_bulk[-1] / crl_bulk[0] if crl_bulk[0] != 0 else 0,
    }

    molecules = list(fold_changes.keys())
    changes = list(fold_changes.values())
    colors_bar = [COLORS[i % len(COLORS)] for i in range(len(molecules))]

    bars = axes[0].bar(molecules, changes, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[0].axhline(y=1, color='red', linestyle='--', linewidth=2, alpha=0.7, label='No change')
    axes[0].set_ylabel("Fold Change (Final/Initial)", fontsize=11)
    axes[0].set_title("Molecule Abundance Changes", fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].tick_params(axis='x', rotation=45)

    # Sigma factor transition
    sigma_data = pd.DataFrame({
        'Time Point': ['Initial', 'Final'],
        'σ70': [sigma70_frac[0], sigma70_frac[-1]],
        'σS': [sigmaS_frac[0], sigmaS_frac[-1]]
    })

    x = np.arange(len(sigma_data['Time Point']))
    width = 0.35

    axes[1].bar(x - width / 2, sigma_data['σ70'], width, label='σ70', color='green', alpha=0.7)
    axes[1].bar(x + width / 2, sigma_data['σS'], width, label='σS', color='magenta', alpha=0.7)

    axes[1].set_ylabel("Fraction", fontsize=11)
    axes[1].set_title("Sigma Factor Shift", fontsize=12, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sigma_data['Time Point'])
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "summary_statistics.png"),
                dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: summary_statistics.png")
    plt.close()

    # ========================================================================
    # Save Data to CSV
    # ========================================================================
    print("\n[4/4] Saving data files...")

    # Create comprehensive dataframe
    results_df = pd.DataFrame({
        'time_s': time_points,
        'time_min': time_min,
        'ppgpp_conc_uM': ppgpp_conc * 1e6,
        'rpos_level': rpos_level,
        'sigma70_fraction': sigma70_frac,
        'sigmaS_fraction': sigmaS_frac,
        'ppgpp_bulk': ppgpp_bulk,
        'rpos_bulk': rpos_bulk,
        'rpod_bulk': rpod_bulk,
        'spot_bulk': spot_bulk,
        'crl_bulk': crl_bulk,
    })

    csv_path = os.path.join(output_dir, "stationary_phase_data.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"  ✓ Saved: stationary_phase_data.csv")

    # Summary statistics
    summary_data = {
        'Molecule': molecules,
        'Initial_Count': [ppgpp_bulk[0], rpos_bulk[0], rpod_bulk[0], spot_bulk[0], crl_bulk[0]],
        'Final_Count': [ppgpp_bulk[-1], rpos_bulk[-1], rpod_bulk[-1], spot_bulk[-1], crl_bulk[-1]],
        'Max_Count': [ppgpp_bulk.max(), rpos_bulk.max(), rpod_bulk.max(), spot_bulk.max(), crl_bulk.max()],
        'Mean_Count': [ppgpp_bulk.mean(), rpos_bulk.mean(), rpod_bulk.mean(), spot_bulk.mean(), crl_bulk.mean()],
        'Fold_Change': changes,
    }

    summary_df = pd.DataFrame(summary_data)
    summary_path = os.path.join(output_dir, "molecule_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"  ✓ Saved: molecule_summary.csv")

    # ========================================================================
    # Print Summary Report
    # ========================================================================
    print("\n" + "=" * 80)
    print("Analysis Complete!")
    print("=" * 80)
    print(f"\nResults saved to: {output_dir}/")
    print(f"\nSimulation Summary:")
    print(f"  - Duration: {time_min[-1]:.2f} minutes")
    print(f"  - Time points: {len(time_points)}")
    print(f"  - Initial growth rate: 0.3 (stationary phase conditions)")

    print(f"\nKey Results:")
    print(f"  - ppGpp accumulation: {fold_changes['ppGpp']:.2f}x")
    print(f"  - RpoS upregulation: {fold_changes['RpoS']:.2f}x")
    print(f"  - Sigma factor shift: σ70 {sigma70_frac[0]:.3f}→{sigma70_frac[-1]:.3f}, "
          f"σS {sigmaS_frac[0]:.3f}→{sigmaS_frac[-1]:.3f}")

    print(f"\nGenerated files:")
    print(f"  1. stationary_phase_overview.png - Main comprehensive figure")
    print(f"  2. detailed_dynamics.png - Detailed time series")
    print(f"  3. summary_statistics.png - Statistical summaries")
    print(f"  4. stationary_phase_data.csv - Full time series data")
    print(f"  5. molecule_summary.csv - Summary statistics")

    print("\n" + "=" * 80)

    return results_df, summary_df


if __name__ == "__main__":
    # Run simulation and generate plots
    results_df, summary_df = run_simulation_and_plot()

    # Display first few rows of data
    print("\nFirst 5 time points of data:")
    print(results_df.head())

    print("\nMolecule summary:")
    print(summary_df.to_string(index=False))