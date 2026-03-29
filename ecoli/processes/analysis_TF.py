"""
Plotting Script for Sigma Factor Competition Analysis

Generates comprehensive visualizations of:
1. Sigma competition dynamics during stationary phase entry
2. ppGpp accumulation and RpoS upregulation
3. Competition surfaces and phase diagrams
4. Time course dynamics
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns

# Import the model classes
from new_ecoli_transcript_initiation import (
    SigmaFactorCompetitionModel,
    StationaryPhaseController,
    TranscriptInitiationRpoS,
    AVOGADRO
)

# Output directory
OUTPUT_DIR = "out/sigma_competition_analysis"

# Color schemes
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']


def simulate_stationary_phase_transition(duration=600, dt=10):
    """
    Simulate stationary phase transition with nutrient depletion.

    Args:
        duration: Total simulation time (seconds)
        dt: Time step (seconds)

    Returns:
        DataFrame with time series data
    """
    print("\n[1/5] Running stationary phase simulation...")

    # Initialize controller
    controller = StationaryPhaseController({
        'spot_synthesis_rate': 100.0,
        'spot_degradation_rate': 50.0,
        'growth_rate_threshold': 0.5,
        'rpos_basal_synthesis': 1.0,
        'rpos_max_synthesis': 10.0,
        'ppgpp_K_rpos': 100.0,
        'ppgpp_hill_rpos': 2.0,
        'rpos_deg_exponential': 0.1,
        'rpos_deg_stationary': 0.01,
        'rpod_affinity': 1.0,
        'rpos_affinity': 0.3,
        'crl_boost_factor': 5.0,
    })

    # Initial conditions (molecule counts)
    rnap_core = 1000
    rpod = 2000
    rpos = 50
    ppgpp = 10
    crl = 20
    spot = 100

    volume = 1e-15  # L

    # Time points
    time_points = np.arange(0, duration + dt, dt)

    # Storage arrays
    data = {
        'time': time_points,
        'time_min': time_points / 60,
        'growth_rate': [],
        'nutrients': [],
        'ppgpp': [],
        'ppgpp_conc': [],
        'rpos': [],
        'rpod': [],
        'crl': [],
        'spot': [],
        'sigma70_frac': [],
        'sigmaS_frac': [],
        'E_sigma70': [],
        'E_sigmaS': [],
    }

    # Simulate
    for t in time_points:
        # Nutrient depletion and growth rate decline
        progress = t / duration
        nutrients = max(50, 1000 * (1 - progress))
        growth_rate = max(0.1, 1.0 * (1 - progress))

        # SpoT activity and ppGpp dynamics
        spot_activity = controller.calculate_spot_activity(growth_rate, nutrients)
        ppgpp += spot_activity['net_synthesis'] * dt
        ppgpp = max(0, ppgpp)

        # Convert to concentration (nM)
        ppgpp_conc = ppgpp / (AVOGADRO * volume) * 1e9

        # RpoS synthesis and degradation
        rpos_synth = controller.calculate_rpos_synthesis(ppgpp_conc, growth_rate)
        rpos_deg = controller.calculate_rpos_degradation(growth_rate)
        rpos += (rpos_synth - rpos_deg * rpos) * dt
        rpos = max(0, rpos)

        # Crl accumulation in stationary phase
        if growth_rate < 0.5:
            crl += 0.5 * dt

        # Sigma competition
        crl_present = crl > 10
        competition = controller.calculate_sigma_competition(
            rnap_core, rpod, rpos, crl_present=crl_present
        )

        # Store data
        data['growth_rate'].append(growth_rate)
        data['nutrients'].append(nutrients)
        data['ppgpp'].append(ppgpp)
        data['ppgpp_conc'].append(ppgpp_conc)
        data['rpos'].append(rpos)
        data['rpod'].append(rpod)
        data['crl'].append(crl)
        data['spot'].append(spot)
        data['sigma70_frac'].append(competition['f_sigma70'])
        data['sigmaS_frac'].append(competition['f_sigmaS'])
        data['E_sigma70'].append(competition['E_sigma70'])
        data['E_sigmaS'].append(competition['E_sigmaS'])

    df = pd.DataFrame(data)
    print(f"  ✓ Completed {len(time_points)} time steps")

    return df


def plot_time_course(df, output_dir):
    """Plot comprehensive time course of stationary phase transition."""
    print("\n[2/5] Creating time course plots...")

    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.3)

    # Plot 1: Environmental conditions
    ax1 = fig.add_subplot(gs[0, 0])
    ax1_twin = ax1.twinx()
    l1 = ax1.plot(df['time_min'], df['growth_rate'], 'b-', linewidth=2.5, label='Growth Rate')
    l2 = ax1_twin.plot(df['time_min'], df['nutrients'], 'g-', linewidth=2.5, label='Nutrients')
    ax1.set_xlabel('Time (min)', fontsize=11)
    ax1.set_ylabel('Growth Rate (h⁻¹)', fontsize=11, color='b')
    ax1_twin.set_ylabel('Nutrients (AU)', fontsize=11, color='g')
    ax1.set_title('Environmental Conditions', fontsize=12, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1_twin.tick_params(axis='y', labelcolor='g')
    ax1.grid(True, alpha=0.3)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right')

    # Plot 2: ppGpp accumulation
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(df['time_min'], df['ppgpp'], 'r-', linewidth=2.5)
    ax2.fill_between(df['time_min'], df['ppgpp'], alpha=0.3, color='red')
    ax2.set_xlabel('Time (min)', fontsize=11)
    ax2.set_ylabel('ppGpp (molecules)', fontsize=11)
    ax2.set_title('ppGpp Accumulation (Stringent Response)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # Plot 3: RpoS upregulation
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(df['time_min'], df['rpos'], 'purple', linewidth=2.5)
    ax3.fill_between(df['time_min'], df['rpos'], alpha=0.3, color='purple')
    ax3.set_xlabel('Time (min)', fontsize=11)
    ax3.set_ylabel('RpoS (molecules)', fontsize=11)
    ax3.set_title('RpoS (σS) Accumulation', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)

    # Plot 4: Sigma factor competition
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(df['time_min'], df['sigma70_frac'], 'g-', linewidth=2.5,
             label='σ70 (RpoD)', marker='o', markersize=4, markevery=max(1, len(df) // 15))
    ax4.plot(df['time_min'], df['sigmaS_frac'], 'm-', linewidth=2.5,
             label='σS (RpoS)', marker='s', markersize=4, markevery=max(1, len(df) // 15))
    ax4.fill_between(df['time_min'], df['sigma70_frac'], alpha=0.2, color='green')
    ax4.fill_between(df['time_min'], df['sigmaS_frac'], alpha=0.2, color='magenta')
    ax4.set_xlabel('Time (min)', fontsize=11)
    ax4.set_ylabel('Fraction of Core RNAP', fontsize=11)
    ax4.set_title('Sigma Factor Competition', fontsize=12, fontweight='bold')
    ax4.legend(loc='best')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(-0.05, 1.05)

    # Plot 5: Holoenzyme concentrations
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(df['time_min'], df['E_sigma70'], 'g-', linewidth=2.5, label='E·σ70')
    ax5.plot(df['time_min'], df['E_sigmaS'], 'm-', linewidth=2.5, label='E·σS')
    ax5.set_xlabel('Time (min)', fontsize=11)
    ax5.set_ylabel('Holoenzyme (nM)', fontsize=11)
    ax5.set_title('RNAP Holoenzyme Concentrations', fontsize=12, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # Plot 6: Regulatory proteins
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.plot(df['time_min'], df['rpos'], label='RpoS', linewidth=2, marker='o',
             markersize=3, markevery=max(1, len(df) // 15))
    ax6.plot(df['time_min'], df['rpod'], label='RpoD', linewidth=2, marker='s',
             markersize=3, markevery=max(1, len(df) // 15))
    ax6.plot(df['time_min'], df['crl'], label='Crl', linewidth=2, marker='^',
             markersize=3, markevery=max(1, len(df) // 15))
    ax6.set_xlabel('Time (min)', fontsize=11)
    ax6.set_ylabel('Molecule Count', fontsize=11)
    ax6.set_title('Sigma Factors and Regulators', fontsize=12, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    plt.suptitle('Stationary Phase Transition: Comprehensive Time Course',
                 fontsize=14, fontweight='bold', y=0.995)

    output_path = os.path.join(output_dir, 'time_course_analysis.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: time_course_analysis.png")
    plt.close()


def plot_competition_surfaces(output_dir):
    """Plot 3D surfaces showing sigma competition parameter space."""
    print("\n[3/5] Creating competition surface plots...")

    model = SigmaFactorCompetitionModel()

    # Parameter ranges
    E_range = np.logspace(2, 4, 50)  # 100-10000 nM
    sigma_range = np.logspace(1, 4, 50)  # 10-10000 nM

    E_grid, Sigma_grid = np.meshgrid(E_range, sigma_range)

    # Calculate competition for different scenarios
    f_70_grid = np.zeros_like(E_grid)
    f_S_grid = np.zeros_like(E_grid)
    f_S_crl_grid = np.zeros_like(E_grid)

    for i in range(len(sigma_range)):
        for j in range(len(E_range)):
            # Scenario 1: σ70 dominance (high RpoD)
            result1 = model.solve_two_sigma_competition(
                E_grid[i, j], Sigma_grid[i, j], Sigma_grid[i, j] * 0.05, crl_present=False
            )
            f_70_grid[i, j] = result1['f_sigma70']

            # Scenario 2: σS competition (equal concentrations, no Crl)
            result2 = model.solve_two_sigma_competition(
                E_grid[i, j], Sigma_grid[i, j], Sigma_grid[i, j], crl_present=False
            )
            f_S_grid[i, j] = result2['f_sigmaS']

            # Scenario 3: σS with Crl boost
            result3 = model.solve_two_sigma_competition(
                E_grid[i, j], Sigma_grid[i, j], Sigma_grid[i, j], crl_present=True
            )
            f_S_crl_grid[i, j] = result3['f_sigmaS']

    # Create 3D surface plots
    fig = plt.figure(figsize=(18, 6))

    # Plot 1: σ70 fraction
    ax1 = fig.add_subplot(131, projection='3d')
    surf1 = ax1.plot_surface(np.log10(E_grid), np.log10(Sigma_grid), f_70_grid,
                             cmap='viridis', alpha=0.9, edgecolor='none')
    ax1.set_xlabel('log₁₀(Core RNAP) [nM]', fontsize=10)
    ax1.set_ylabel('log₁₀(RpoD) [nM]', fontsize=10)
    ax1.set_zlabel('f(σ70)', fontsize=10)
    ax1.set_title('σ70-RNAP Fraction', fontsize=11, fontweight='bold')
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=10)

    # Plot 2: σS fraction (no Crl)
    ax2 = fig.add_subplot(132, projection='3d')
    surf2 = ax2.plot_surface(np.log10(E_grid), np.log10(Sigma_grid), f_S_grid,
                             cmap='plasma', alpha=0.9, edgecolor='none')
    ax2.set_xlabel('log₁₀(Core RNAP) [nM]', fontsize=10)
    ax2.set_ylabel('log₁₀(RpoS) [nM]', fontsize=10)
    ax2.set_zlabel('f(σS)', fontsize=10)
    ax2.set_title('σS-RNAP Fraction (no Crl)', fontsize=11, fontweight='bold')
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=10)

    # Plot 3: σS fraction (with Crl)
    ax3 = fig.add_subplot(133, projection='3d')
    surf3 = ax3.plot_surface(np.log10(E_grid), np.log10(Sigma_grid), f_S_crl_grid,
                             cmap='plasma', alpha=0.9, edgecolor='none')
    ax3.set_xlabel('log₁₀(Core RNAP) [nM]', fontsize=10)
    ax3.set_ylabel('log₁₀(RpoS) [nM]', fontsize=10)
    ax3.set_zlabel('f(σS)', fontsize=10)
    ax3.set_title('σS-RNAP Fraction (with Crl)', fontsize=11, fontweight='bold')
    fig.colorbar(surf3, ax=ax3, shrink=0.5, aspect=10)

    plt.suptitle('Sigma Factor Competition Parameter Landscapes',
                 fontsize=13, fontweight='bold')

    output_path = os.path.join(output_dir, 'competition_surfaces.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: competition_surfaces.png")
    plt.close()


def plot_phase_diagram(output_dir):
    """Plot phase diagram of sigma competition regimes."""
    print("\n[4/5] Creating phase diagram...")

    model = SigmaFactorCompetitionModel()

    # Parameter ranges
    rpos_range = np.logspace(0, 3.5, 100)  # 1 to ~3000
    rpod_range = np.logspace(2, 4, 100)  # 100 to 10000

    RpoS_grid, RpoD_grid = np.meshgrid(rpos_range, rpod_range)

    # Fixed core RNAP
    E_total = 1000  # nM

    # Calculate dominance ratio
    ratio_grid = np.zeros_like(RpoS_grid)

    for i in range(len(rpod_range)):
        for j in range(len(rpos_range)):
            result = model.solve_two_sigma_competition(
                E_total, RpoD_grid[i, j], RpoS_grid[i, j], crl_present=False
            )
            f_70 = result['f_sigma70']
            f_S = result['f_sigmaS']
            ratio_grid[i, j] = f_S / (f_70 + 1e-10)

    # Create phase diagram
    fig, ax = plt.subplots(figsize=(12, 10))

    # Contour plot
    levels = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    cs = ax.contourf(np.log10(RpoS_grid), np.log10(RpoD_grid), ratio_grid,
                     levels=30, cmap='RdYlBu_r', alpha=0.9)

    # Contour lines
    cs2 = ax.contour(np.log10(RpoS_grid), np.log10(RpoD_grid), ratio_grid,
                     levels=levels, colors='black', linewidths=0.8, alpha=0.6)
    ax.clabel(cs2, inline=True, fontsize=9, fmt='%.2f')

    ax.set_xlabel('log₁₀(RpoS) [nM]', fontsize=12)
    ax.set_ylabel('log₁₀(RpoD) [nM]', fontsize=12)
    ax.set_title('Sigma Factor Competition Phase Diagram\n(σS/σ70 Dominance Ratio)',
                 fontsize=13, fontweight='bold')

    cbar = plt.colorbar(cs, ax=ax)
    cbar.set_label('σS / σ70 Ratio', fontsize=11)

    # Add regime annotations
    ax.text(0.3, 3.7, 'σ70 Dominant', fontsize=13, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    ax.text(2.8, 2.3, 'σS Dominant', fontsize=13, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
    ax.text(1.5, 3.0, 'Balanced', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    # Equal competition line
    ax.plot([0, 3.5], [2, 4], 'k--', linewidth=2, alpha=0.5, label='Equal Competition')
    ax.legend(fontsize=10)

    plt.grid(True, alpha=0.3)

    output_path = os.path.join(output_dir, 'phase_diagram.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: phase_diagram.png")
    plt.close()


def plot_ppgpp_effects(output_dir):
    """Plot effects of ppGpp on RNAP activity and RpoS synthesis."""
    print("\n[5/5] Creating ppGpp regulation plots...")

    model = SigmaFactorCompetitionModel()

    ppgpp_range = np.logspace(0, 3, 100)  # 1 to 1000 nM

    # Calculate effects
    frac_active = [model.ppGpp_active_fraction(p) for p in ppgpp_range]
    rpos_synth = [model.rpoS_synthesis_rate(p) for p in ppgpp_range]

    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: RNAP activity inhibition
    ax1.plot(ppgpp_range, frac_active, 'r-', linewidth=3)
    ax1.fill_between(ppgpp_range, frac_active, alpha=0.3, color='red')
    ax1.set_xlabel('ppGpp Concentration (nM)', fontsize=12)
    ax1.set_ylabel('Fraction of Active RNAP', fontsize=12)
    ax1.set_title('ppGpp Inhibition of RNAP Activity', fontsize=13, fontweight='bold')
    ax1.set_xscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax1.axvline(x=100, color='gray', linestyle='--', alpha=0.5, label='K = 100 nM')
    ax1.legend()

    # Plot 2: RpoS synthesis activation
    ax2.plot(ppgpp_range, rpos_synth, 'b-', linewidth=3)
    ax2.fill_between(ppgpp_range, rpos_synth, alpha=0.3, color='blue')
    ax2.set_xlabel('ppGpp Concentration (nM)', fontsize=12)
    ax2.set_ylabel('RpoS Synthesis Rate (molecules/s)', fontsize=12)
    ax2.set_title('ppGpp Activation of RpoS Synthesis', fontsize=13, fontweight='bold')
    ax2.set_xscale('log')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=5.5, color='gray', linestyle='--', alpha=0.5, label='Half-max')
    ax2.axvline(x=100, color='gray', linestyle='--', alpha=0.5, label='K = 100 nM')
    ax2.legend()

    plt.suptitle('ppGpp-Mediated Regulation', fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_path = os.path.join(output_dir, 'ppgpp_regulation.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: ppgpp_regulation.png")
    plt.close()


def save_summary_data(df, output_dir):
    """Save simulation data and summary statistics."""
    # Save time series
    csv_path = os.path.join(output_dir, 'simulation_timecourse.csv')
    df.to_csv(csv_path, index=False)
    print(f"\n  ✓ Saved: simulation_timecourse.csv")

    # Calculate summary statistics
    summary = {
        'Metric': [
            'Initial ppGpp', 'Final ppGpp', 'ppGpp Fold Change',
            'Initial RpoS', 'Final RpoS', 'RpoS Fold Change',
            'Initial σ70 Fraction', 'Final σ70 Fraction',
            'Initial σS Fraction', 'Final σS Fraction',
            'Transition Time (min)', 'Final Growth Rate'
        ],
        'Value': [
            df['ppgpp'].iloc[0], df['ppgpp'].iloc[-1],
            df['ppgpp'].iloc[-1] / df['ppgpp'].iloc[0],
            df['rpos'].iloc[0], df['rpos'].iloc[-1],
            df['rpos'].iloc[-1] / df['rpos'].iloc[0],
            df['sigma70_frac'].iloc[0], df['sigma70_frac'].iloc[-1],
            df['sigmaS_frac'].iloc[0], df['sigmaS_frac'].iloc[-1],
            df.loc[df['sigmaS_frac'] >= 0.3, 'time_min'].iloc[0] if any(df['sigmaS_frac'] >= 0.3) else np.nan,
            df['growth_rate'].iloc[-1]
        ]
    }

    summary_df = pd.DataFrame(summary)
    summary_path = os.path.join(output_dir, 'summary_statistics.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"  ✓ Saved: summary_statistics.csv")

    return summary_df


def main():
    """Main function to generate all plots."""
    print("=" * 80)
    print("Sigma Factor Competition Analysis - Comprehensive Visualization")
    print("Based on: new_ecoli_transcript_initiation.py")
    print("=" * 80)

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\nOutput directory: {OUTPUT_DIR}")

    # Run simulation
    df = simulate_stationary_phase_transition(duration=2400, dt=10)

    # Generate all plots
    plot_time_course(df, OUTPUT_DIR)
    plot_competition_surfaces(OUTPUT_DIR)
    plot_phase_diagram(OUTPUT_DIR)
    plot_ppgpp_effects(OUTPUT_DIR)

    # Save data
    summary_df = save_summary_data(df, OUTPUT_DIR)

    # Print summary
    print("\n" + "=" * 80)
    print("Analysis Complete!")
    print("=" * 80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    print("\nGenerated plots:")
    print("  1. time_course_analysis.png - Temporal dynamics")
    print("  2. competition_surfaces.png - 3D parameter landscapes")
    print("  3. phase_diagram.png - Competition regime map")
    print("  4. ppgpp_regulation.png - ppGpp effects")
    print("\nGenerated data:")
    print("  1. simulation_timecourse.csv - Full time series")
    print("  2. summary_statistics.csv - Key metrics")

    print("\nSummary Statistics:")
    print(summary_df.to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    main()
