"""
Sigma Factor Competition Analysis - Mass-Action Kinetics

Analysis of sigma factor binding dynamics using mass-action ODEs.
Based on Mauri & Klumpp (2014) PLoS Comp Biol model.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.integrate import odeint

# Import model from process file
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ecoli.processes.sigma_factor_model import SigmaFactorCompetitionModel, AVOGADRO

# Output directory
OUTPUT_DIR = 'out/analysis/sigma_factor_competition'


def plot_mass_action_dynamics(output_dir):
    """
    Plot full mass-action ODE solution for sigma factor binding.
    """
    print("\n[1/4] Plotting mass-action binding dynamics...")

    # Create model with default parameters
    model = SigmaFactorCompetitionModel()

    # Time-dependent growth rate and nutrients (stationary phase transition)
    def growth_rate_func(t):
        """Growth rate decreases over time"""
        return max(0.1, 1.0 - t / 600)

    def nutrients_func(t):
        """Nutrients deplete linearly"""
        return max(50, 1000 - t * 1.5)

    # Solve dynamics
    result = model.solve_sigma_binding_dynamics(
        R_core_total=1000,
        sigma70_total=2000,
        sigmaS_total=200,
        ppgpp_init=10,
        crl_init=5,
        duration=600,
        dt=1.0,
        growth_rate_func=growth_rate_func,
        nutrients_func=nutrients_func
    )

    time = result['time']

    # Create 6-panel figure
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle('Sigma Factor Binding Dynamics - Mass-Action Kinetics',
                 fontsize=14, fontweight='bold')

    # Panel 1: Free RNAP core
    axes[0, 0].plot(time / 60, result['E_free'], 'k-', linewidth=2)
    axes[0, 0].set_xlabel('Time (min)')
    axes[0, 0].set_ylabel('Free Core RNAP (molecules)')
    axes[0, 0].set_title('(A) Free Core RNAP')
    axes[0, 0].grid(True, alpha=0.3)

    # Panel 2: Holoenzymes
    axes[0, 1].plot(time / 60, result['E_sigma70'], 'b-', linewidth=2, label='E·σ70')
    axes[0, 1].plot(time / 60, result['E_sigmaS'], 'r-', linewidth=2, label='E·σS')
    axes[0, 1].set_xlabel('Time (min)')
    axes[0, 1].set_ylabel('Holoenzyme (molecules)')
    axes[0, 1].set_title('(B) Holoenzyme Formation')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Panel 3: Free sigma factors
    axes[1, 0].plot(time / 60, result['sigma70_free'], 'b--', linewidth=2, label='Free σ70')
    axes[1, 0].plot(time / 60, result['sigmaS_free'], 'r--', linewidth=2, label='Free σS')
    axes[1, 0].set_xlabel('Time (min)')
    axes[1, 0].set_ylabel('Free Sigma (molecules)')
    axes[1, 0].set_title('(C) Free Sigma Factors')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Panel 4: ppGpp and RpoS
    ax4 = axes[1, 1]
    ax4_twin = ax4.twinx()
    ax4.plot(time / 60, result['ppGpp'], 'g-', linewidth=2, label='ppGpp')
    ax4_twin.plot(time / 60, result['RpoS'], 'm-', linewidth=2, label='RpoS')
    ax4.set_xlabel('Time (min)')
    ax4.set_ylabel('ppGpp (molecules)', color='g')
    ax4_twin.set_ylabel('RpoS (molecules)', color='m')
    ax4.set_title('(D) Regulatory Molecules')
    ax4.grid(True, alpha=0.3)

    # Panel 5: Sigma fractions
    f_sigma70 = result['E_sigma70'] / 1000
    f_sigmaS = result['E_sigmaS'] / 1000
    axes[2, 0].plot(time / 60, f_sigma70, 'b-', linewidth=2, label='f(σ70)')
    axes[2, 0].plot(time / 60, f_sigmaS, 'r-', linewidth=2, label='f(σS)')
    axes[2, 0].set_xlabel('Time (min)')
    axes[2, 0].set_ylabel('Fraction of Core RNAP')
    axes[2, 0].set_title('(E) Sigma Factor Fractions')
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)

    # Panel 6: Growth rate and Crl
    ax6 = axes[2, 1]
    ax6_twin = ax6.twinx()
    growth_rates = [growth_rate_func(t) for t in time]
    ax6.plot(time / 60, growth_rates, 'k-', linewidth=2, label='Growth Rate')
    ax6_twin.plot(time / 60, result['Crl'], 'c-', linewidth=2, label='Crl')
    ax6.set_xlabel('Time (min)')
    ax6.set_ylabel('Growth Rate (1/h)', color='k')
    ax6_twin.set_ylabel('Crl (molecules)', color='c')
    ax6.set_title('(F) Growth Rate & Crl')
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'mass_action_dynamics.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")

    return result


def plot_equilibrium_vs_dynamics(output_dir):
    """
    Compare equilibrium approximation vs full ODE dynamics.
    """
    print("\n[2/4] Comparing equilibrium vs dynamics...")

    model = SigmaFactorCompetitionModel()

    # Constant conditions
    growth_func = lambda t: 0.5
    nut_func = lambda t: 500

    # Solve dynamics
    result = model.solve_sigma_binding_dynamics(
        R_core_total=1000,
        sigma70_total=2000,
        sigmaS_total=200,
        ppgpp_init=10,
        crl_init=5,
        duration=10,
        dt=0.1,
        growth_rate_func=growth_func,
        nutrients_func=nut_func
    )

    # Calculate equilibrium prediction
    equilibrium = model.solve_two_sigma_competition(
        R_core=1000,
        sigma70=2000,
        sigmaS=200,
        crl_present=False
    )

    time = result['time']

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Equilibrium Approximation vs Full Dynamics',
                 fontsize=14, fontweight='bold')

    # Panel 1: E·σ70
    axes[0].plot(time, result['E_sigma70'], 'b-', linewidth=2, label='Full ODE')
    axes[0].axhline(equilibrium['E_sigma70'], color='b', linestyle='--',
                    linewidth=2, label='Equilibrium')
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('E·σ70 (molecules)')
    axes[0].set_title('Sigma-70 Holoenzyme')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Panel 2: E·σS
    axes[1].plot(time, result['E_sigmaS'], 'r-', linewidth=2, label='Full ODE')
    axes[1].axhline(equilibrium['E_sigmaS'], color='r', linestyle='--',
                    linewidth=2, label='Equilibrium')
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('E·σS (molecules)')
    axes[1].set_title('Sigma-S Holoenzyme')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'equilibrium_vs_dynamics.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def plot_binding_kinetics_phase_space(output_dir):
    """
    Plot phase space trajectories for different initial conditions.
    """
    print("\n[3/4] Plotting phase space trajectories...")

    # Get default parameters and ensure volume is set
    default_params = SigmaFactorCompetitionModel.get_default_params()
    model = SigmaFactorCompetitionModel(default_params)

    growth_func = lambda t: 0.5
    nut_func = lambda t: 500

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Phase Space Trajectories - Binding Dynamics',
                 fontsize=14, fontweight='bold')

    # Different initial conditions
    initial_conditions = [
        {'sigmaS': 50, 'label': 'Low σS', 'color': 'blue'},
        {'sigmaS': 200, 'label': 'Medium σS', 'color': 'green'},
        {'sigmaS': 500, 'label': 'High σS', 'color': 'red'},
    ]

    for ic in initial_conditions:
        result = model.solve_sigma_binding_dynamics(
            R_core_total=1000,
            sigma70_total=2000,
            sigmaS_total=ic['sigmaS'],
            ppgpp_init=10,
            crl_init=5,
            duration=10,
            dt=0.1,
            growth_rate_func=growth_func,
            nutrients_func=nut_func
        )

        # Panel 1: E·σ70 vs E·σS
        axes[0].plot(result['E_sigma70'], result['E_sigmaS'],
                    linewidth=2, label=ic['label'], color=ic['color'])
        axes[0].scatter(result['E_sigma70'][0], result['E_sigmaS'][0],
                       s=100, marker='o', color=ic['color'], zorder=5)
        axes[0].scatter(result['E_sigma70'][-1], result['E_sigmaS'][-1],
                       s=100, marker='s', color=ic['color'], zorder=5)

        # Panel 2: Free core vs E·σS
        axes[1].plot(result['E_free'], result['E_sigmaS'],
                    linewidth=2, label=ic['label'], color=ic['color'])
        axes[1].scatter(result['E_free'][0], result['E_sigmaS'][0],
                       s=100, marker='o', color=ic['color'], zorder=5)
        axes[1].scatter(result['E_free'][-1], result['E_sigmaS'][-1],
                       s=100, marker='s', color=ic['color'], zorder=5)

    axes[0].set_xlabel('E·σ70 (molecules)')
    axes[0].set_ylabel('E·σS (molecules)')
    axes[0].set_title('Holoenzyme Competition')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Free Core RNAP (molecules)')
    axes[1].set_ylabel('E·σS (molecules)')
    axes[1].set_title('Core RNAP Depletion')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'phase_space_trajectories.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def plot_rate_constant_effects(output_dir):
    """
    Plot effects of varying forward/backward rate constants.
    """
    print("\n[4/4] Plotting rate constant effects...")

    # Test different Kd values (keeping kf constant)
    kf = 1e6  # M^-1 s^-1
    Kd_values = [0.1, 0.3, 1.0, 3.0, 10.0]  # nM

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Effect of Dissociation Constants on Binding Dynamics',
                 fontsize=14, fontweight='bold')

    for Kd in Kd_values:
        # Get default parameters first
        default_params = SigmaFactorCompetitionModel.get_default_params()
        # Update only the parameters we want to change
        default_params.update({
            'K_sigma70': 1.0,
            'K_sigmaS': Kd,
            'kf_sigma_core': kf
        })
        model = SigmaFactorCompetitionModel(default_params)

        growth_func = lambda t: 0.5
        nut_func = lambda t: 500

        result = model.solve_sigma_binding_dynamics(
            R_core_total=1000,
            sigma70_total=2000,
            sigmaS_total=200,
            ppgpp_init=10,
            crl_init=5,
            duration=10,
            dt=0.1,
            growth_rate_func=growth_func,
            nutrients_func=nut_func
        )

        time = result['time']

        # Plot E·σS formation
        axes[0, 0].plot(time, result['E_sigmaS'], linewidth=2,
                        label=f'Kd={Kd} nM')

        # Plot fraction
        f_sigmaS = result['E_sigmaS'] / 1000
        axes[0, 1].plot(time, f_sigmaS, linewidth=2,
                        label=f'Kd={Kd} nM')

        # Plot free sigmaS
        axes[1, 0].plot(time, result['sigmaS_free'], linewidth=2,
                        label=f'Kd={Kd} nM')

        # Plot derivative (rate)
        rate = np.gradient(result['E_sigmaS'], time)
        axes[1, 1].plot(time, rate, linewidth=2,
                        label=f'Kd={Kd} nM')

    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('E·σS (molecules)')
    axes[0, 0].set_title('Holoenzyme Formation')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('f(σS)')
    axes[0, 1].set_title('Sigma-S Fraction')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Free σS (molecules)')
    axes[1, 0].set_title('Free Sigma-S Depletion')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('d[E·σS]/dt (molecules/s)')
    axes[1, 1].set_title('Binding Rate')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'rate_constant_effects.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def save_dynamics_data(result, output_dir):
    """Save time series data to CSV."""
    print("\nSaving time series data...")

    import csv
    output_path = os.path.join(output_dir, 'mass_action_timecourse.csv')

    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time_s', 'E_free', 'sigma70_free', 'sigmaS_free',
                        'E_sigma70', 'E_sigmaS', 'ppGpp', 'RpoS', 'Crl'])

        for i in range(len(result['time'])):
            writer.writerow([
                result['time'][i],
                result['E_free'][i],
                result['sigma70_free'][i],
                result['sigmaS_free'][i],
                result['E_sigma70'][i],
                result['E_sigmaS'][i],
                result['ppGpp'][i],
                result['RpoS'][i],
                result['Crl'][i],
            ])

    print(f"  ✓ Saved: {output_path}")


def main():
    """Main plotting function."""
    print("=" * 80)
    print("Sigma Factor Binding Dynamics - Mass-Action Kinetics")
    print("=" * 80)

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\nOutput directory: {OUTPUT_DIR}")

    # Generate plots
    result = plot_mass_action_dynamics(OUTPUT_DIR)
    plot_equilibrium_vs_dynamics(OUTPUT_DIR)
    plot_binding_kinetics_phase_space(OUTPUT_DIR)
    plot_rate_constant_effects(OUTPUT_DIR)

    # Save data
    save_dynamics_data(result, OUTPUT_DIR)

    print("\n" + "=" * 80)
    print("Plotting Complete!")
    print("=" * 80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    print("\nGenerated plots:")
    print("  1. mass_action_dynamics.png - Full ODE solution (6 panels)")
    print("  2. equilibrium_vs_dynamics.png - Comparison with equilibrium")
    print("  3. phase_space_trajectories.png - Phase space dynamics")
    print("  4. rate_constant_effects.png - Parameter sensitivity")
    print("\nGenerated data:")
    print("  1. mass_action_timecourse.csv - Full time series")
    print("=" * 80)


if __name__ == "__main__":
    main()