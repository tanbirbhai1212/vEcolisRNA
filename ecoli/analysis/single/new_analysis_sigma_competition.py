"""
Comprehensive analysis and visualization of sigma factor competition during
stationary phase transition.

This script generates multiple publication-quality plots showing:
1. Time course of ppGpp, RpoS, and sigma competition
2. Parameter landscapes (3D surfaces)
3. Phase diagrams
4. ppGpp regulation effects

Uses: sigma_factor_competion_model.py
Based on: Mauri & Klumpp (2014) PLoS Comp Biol
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns

from ecoli.processes.sigma_factor_competion_model import (
    SigmaFactorCompetitionModel,
    StationaryPhaseController,
    AVOGADRO
)

# Configuration
OUTPUT_DIR = "out/sigma_competition_analysis"
sns.set_context("paper", font_scale=1.2)
sns.set_style("whitegrid")


# =============================================================================
# Simulation Functions
# =============================================================================

def simulate_stationary_phase_transition(duration=2400, dt=10):
    """
    Simulate stationary phase transition with nutrient depletion.

    Args:
        duration: Total simulation time (seconds)
        dt: Time step (seconds)

    Returns:
        DataFrame with time series data
    """
    print("\n[1/5] Running stationary phase simulation...")

    # Initialize controller with corrected parameter names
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
        # Use correct parameter names that SigmaFactorCompetitionModel expects
        'K_sigma70': 1.0,  # Changed from 'rpod_affinity'
        'K_sigmaS': 0.3,   # Changed from 'rpos_affinity'
        'crl_boost_factor': 5.0,
        'n_ppGpp': 2.0,
        'K_ppGpp': 100.0,
        'k_rpoS_synth_basal': 1.0,
        'k_rpoS_synth_max': 10.0,
        'k_rpoS_deg_exp': 0.1,
        'k_rpoS_deg_stat': 0.01,
        'growth_rate': 1.0,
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


# =============================================================================
# Plotting Functions
# =============================================================================

def plot_time_course(df, output_dir):
    """Generate comprehensive time course plots (6 panels)."""
    print("\n[2/5] Generating time course plots...")

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    fig.suptitle('Stationary Phase Transition: Temporal Dynamics', fontsize=14, fontweight='bold')

    # Panel 1: Growth rate and nutrients
    ax = axes[0, 0]
    ax2 = ax.twinx()
    ln1 = ax.plot(df['time_min'], df['growth_rate'], 'b-', label='Growth rate', linewidth=2)
    ln2 = ax2.plot(df['time_min'], df['nutrients'], 'g--', label='Nutrients', linewidth=2)
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('Growth rate (h⁻¹)', color='b')
    ax2.set_ylabel('Nutrients (a.u.)', color='g')
    ax.tick_params(axis='y', labelcolor='b')
    ax2.tick_params(axis='y', labelcolor='g')
    lns = ln1 + ln2
    labs = [l.get_label() for l in lns]
    ax.legend(lns, labs, loc='upper right')
    ax.set_title('Environmental Conditions')

    # Panel 2: ppGpp dynamics
    ax = axes[0, 1]
    ax.plot(df['time_min'], df['ppgpp_conc'], 'r-', linewidth=2)
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('ppGpp (nM)')
    ax.set_title('Alarmone Accumulation')
    ax.grid(True, alpha=0.3)

    # Panel 3: RpoS level
    ax = axes[1, 0]
    ax.plot(df['time_min'], df['rpos'], 'purple', linewidth=2)
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('RpoS (molecules)')
    ax.set_title('Stationary Phase Sigma Factor')
    ax.grid(True, alpha=0.3)

    # Panel 4: Sigma competition
    ax = axes[1, 1]
    ax.plot(df['time_min'], df['sigma70_frac'], 'b-', label='σ70', linewidth=2)
    ax.plot(df['time_min'], df['sigmaS_frac'], 'r-', label='σS', linewidth=2)
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('Fraction of core RNAP')
    ax.set_title('Sigma Factor Competition')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 5: Holoenzyme concentrations
    ax = axes[2, 0]
    ax.plot(df['time_min'], df['E_sigma70'], 'b-', label='E·σ70', linewidth=2)
    ax.plot(df['time_min'], df['E_sigmaS'], 'r-', label='E·σS', linewidth=2)
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('Holoenzyme (molecules)')
    ax.set_title('Active RNAP Holoenzymes')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 6: Phase portrait
    ax = axes[2, 1]
    scatter = ax.scatter(df['ppgpp_conc'], df['sigmaS_frac'], 
                        c=df['time_min'], cmap='viridis', s=20)
    ax.set_xlabel('ppGpp (nM)')
    ax.set_ylabel('σS fraction')
    ax.set_title('Phase Portrait')
    plt.colorbar(scatter, ax=ax, label='Time (min)')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'time_course_analysis.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def plot_competition_surfaces(output_dir):
    """Generate 3D surface plots showing competition landscapes."""
    print("\n[3/5] Generating competition surface plots...")

    model = SigmaFactorCompetitionModel()

    # Parameter ranges
    sigma70_range = np.linspace(100, 3000, 50)
    sigmaS_range = np.linspace(10, 500, 50)
    S70, SS = np.meshgrid(sigma70_range, sigmaS_range)

    R_core = 1000

    # Calculate surfaces
    f_sigma70 = np.zeros_like(S70)
    f_sigmaS = np.zeros_like(SS)
    response_coef = np.zeros_like(S70)

    for i in range(len(sigmaS_range)):
        for j in range(len(sigma70_range)):
            result = model.solve_two_sigma_competition(R_core, S70[i, j], SS[i, j])
            f_sigma70[i, j] = result['f_sigma70']
            f_sigmaS[i, j] = result['f_sigmaS']
            response_coef[i, j] = model.response_coefficient(S70[i, j], SS[i, j], R_core, 'sigmaS')

    # Create figure
    fig = plt.figure(figsize=(15, 5))

    # Surface 1: σ70 fraction
    ax1 = fig.add_subplot(131, projection='3d')
    surf1 = ax1.plot_surface(S70, SS, f_sigma70, cmap='Blues', alpha=0.8)
    ax1.set_xlabel('σ70 (molecules)')
    ax1.set_ylabel('σS (molecules)')
    ax1.set_zlabel('f(σ70)')
    ax1.set_title('σ70 RNAP Fraction')
    plt.colorbar(surf1, ax=ax1, shrink=0.5)

    # Surface 2: σS fraction
    ax2 = fig.add_subplot(132, projection='3d')
    surf2 = ax2.plot_surface(S70, SS, f_sigmaS, cmap='Reds', alpha=0.8)
    ax2.set_xlabel('σ70 (molecules)')
    ax2.set_ylabel('σS (molecules)')
    ax2.set_zlabel('f(σS)')
    ax2.set_title('σS RNAP Fraction')
    plt.colorbar(surf2, ax=ax2, shrink=0.5)

    # Surface 3: Response coefficient
    ax3 = fig.add_subplot(133, projection='3d')
    surf3 = ax3.plot_surface(S70, SS, response_coef, cmap='viridis', alpha=0.8)
    ax3.set_xlabel('σ70 (molecules)')
    ax3.set_ylabel('σS (molecules)')
    ax3.set_zlabel('Response coef.')
    ax3.set_title('σS Sensitivity')
    plt.colorbar(surf3, ax=ax3, shrink=0.5)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'competition_surfaces.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def plot_phase_diagram(df, output_dir):
    """Generate phase diagram showing competition regimes."""
    print("\n[4/5] Generating phase diagram...")

    fig, ax = plt.subplots(figsize=(8, 6))

    # Color by sigma competition regime
    regime = np.where(df['sigmaS_frac'] > 0.5, 'σS dominant',
                     np.where(df['sigmaS_frac'] > 0.2, 'Competition', 'σ70 dominant'))

    colors = {'σ70 dominant': 'blue', 'Competition': 'purple', 'σS dominant': 'red'}
    for reg in ['σ70 dominant', 'Competition', 'σS dominant']:
        mask = regime == reg
        ax.scatter(df.loc[mask, 'growth_rate'], df.loc[mask, 'ppgpp_conc'],
                  c=colors[reg], label=reg, s=50, alpha=0.6)

    ax.set_xlabel('Growth rate (h⁻¹)')
    ax.set_ylabel('ppGpp (nM)')
    ax.set_title('Competition Phase Diagram')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'phase_diagram.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def plot_ppgpp_effects(output_dir):
    """Plot ppGpp regulation effects on RpoS and RNAP."""
    print("\n[5/5] Generating ppGpp regulation plots...")

    model = SigmaFactorCompetitionModel()
    ppgpp_range = np.linspace(0, 500, 100)

    # Calculate effects
    rpos_synth = [model.rpoS_synthesis_rate(p, growth_rate=0.3) for p in ppgpp_range]
    rnap_active = [model.ppGpp_active_fraction(p) for p in ppgpp_range]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # RpoS synthesis
    ax1.plot(ppgpp_range, rpos_synth, 'r-', linewidth=2)
    ax1.set_xlabel('ppGpp (nM)')
    ax1.set_ylabel('RpoS synthesis rate (mol/s)')
    ax1.set_title('ppGpp Activation of RpoS')
    ax1.grid(True, alpha=0.3)
    ax1.axvline(100, color='gray', linestyle='--', alpha=0.5, label='K_ppGpp')
    ax1.legend()

    # RNAP activity
    ax2.plot(ppgpp_range, rnap_active, 'b-', linewidth=2)
    ax2.set_xlabel('ppGpp (nM)')
    ax2.set_ylabel('Active RNAP fraction')
    ax2.set_title('ppGpp Inhibition of RNAP')
    ax2.grid(True, alpha=0.3)
    ax2.axvline(100, color='gray', linestyle='--', alpha=0.5, label='K_ppGpp')
    ax2.legend()

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'ppgpp_regulation.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


# =============================================================================
# Data Export
# =============================================================================

def save_summary_data(df, output_dir):
    """Save time course and summary statistics."""
    # Save full time course
    timecourse_path = os.path.join(output_dir, 'simulation_timecourse.csv')
    df.to_csv(timecourse_path, index=False)
    print(f"\n  ✓ Saved time course: {timecourse_path}")

    # Create summary statistics
    summary = pd.DataFrame({
        'Metric': [
            'Initial growth rate',
            'Final growth rate',
            'Initial ppGpp (nM)',
            'Final ppGpp (nM)',
            'ppGpp fold-change',
            'Initial RpoS',
            'Final RpoS',
            'RpoS fold-change',
            'Initial σS fraction',
            'Final σS fraction',
            'Max σS fraction',
        ],
        'Value': [
            df['growth_rate'].iloc[0],
            df['growth_rate'].iloc[-1],
            df['ppgpp_conc'].iloc[0],
            df['ppgpp_conc'].iloc[-1],
            df['ppgpp_conc'].iloc[-1] / df['ppgpp_conc'].iloc[0],
            df['rpos'].iloc[0],
            df['rpos'].iloc[-1],
            df['rpos'].iloc[-1] / df['rpos'].iloc[0],
            df['sigmaS_frac'].iloc[0],
            df['sigmaS_frac'].iloc[-1],
            df['sigmaS_frac'].max(),
        ]
    })

    summary_path = os.path.join(output_dir, 'summary_statistics.csv')
    summary.to_csv(summary_path, index=False)
    print(f"  ✓ Saved summary: {summary_path}")

    return summary


# =============================================================================
# Main Execution
# =============================================================================

def main():
    """Main function to generate all plots."""
    print("=" * 80)
    print("Sigma Factor Competition Analysis - Comprehensive Visualization")
    print("Using classes from: sigma_factor_competion_model.py")
    print("Based on: Mauri & Klumpp (2014) PLoS Comp Biol")
    print("=" * 80)

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\nOutput directory: {OUTPUT_DIR}")

    # Run simulation
    df = simulate_stationary_phase_transition(duration=2400, dt=10)

    # Generate all plots
    plot_time_course(df, OUTPUT_DIR)
    plot_competition_surfaces(OUTPUT_DIR)
    plot_phase_diagram(df, OUTPUT_DIR)
    plot_ppgpp_effects(OUTPUT_DIR)

    # Save data
    summary_df = save_summary_data(df, OUTPUT_DIR)

    # Print summary
    print("\n" + "=" * 80)
    print("Analysis Complete!")
    print("=" * 80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    print("\nGenerated plots:")
    print("  1. time_course_analysis.png - Temporal dynamics (6 panels)")
    print("  2. competition_surfaces.png - 3D parameter landscapes (3 panels)")
    print("  3. phase_diagram.png - Competition regime map")
    print("  4. ppgpp_regulation.png - ppGpp effects (2 panels)")
    print("\nGenerated data:")
    print("  1. simulation_timecourse.csv - Full time series")
    print("  2. summary_statistics.csv - Key metrics")

    print("\nSummary Statistics:")
    print(summary_df.to_string(index=False))
    
    print(f"\nSimulation Highlights:")
    print(f"  - Duration: {df['time_min'].iloc[-1]:.1f} minutes")
    print(f"  - ppGpp increased {df['ppgpp'].iloc[-1]/df['ppgpp'].iloc[0]:.1f}-fold")
    print(f"  - RpoS increased {df['rpos'].iloc[-1]/df['rpos'].iloc[0]:.1f}-fold")
    print(f"  - σS fraction: {df['sigmaS_frac'].iloc[0]:.3f} → {df['sigmaS_frac'].iloc[-1]:.3f}")
    print("=" * 80)


if __name__ == "__main__":
    main()