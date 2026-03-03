"""
Sigma Factor Competition Simulation Using ODEs
Proper ODE integration with scipy.integrate.odeint
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.integrate import odeint

from ecoli.processes.new_ecoli_transcript_initiation import (
    SigmaFactorCompetitionModel,
    StationaryPhaseController,
    AVOGADRO
)

OUTPUT_DIR = "out/sigma_ode_simulation"
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']


# ============================================================================
# ODE System Definition
# ============================================================================

def sigma_competition_odes(y, t, params):
    """
    System of ODEs for sigma factor competition dynamics.

    State vector y = [ppGpp, RpoS, RpoD, Crl, Nutrients, Growth_rate]

    Args:
        y: State vector
        t: Current time (seconds)
        params: Dictionary of parameters

    Returns:
        dydt: Time derivatives of state vector
    """
    # Unpack state variables
    ppGpp, RpoS, RpoD, Crl, nutrients, growth_rate = y

    # Unpack parameters
    volume = params['volume']
    rnap_core = params['rnap_core']
    spot_synth_rate = params['spot_synthesis_rate']
    spot_deg_rate = params['spot_degradation_rate']
    growth_threshold = params['growth_rate_threshold']
    rpos_basal = params['rpos_basal_synthesis']
    rpos_max = params['rpos_max_synthesis']
    ppgpp_K = params['ppgpp_K_rpos']
    ppgpp_hill = params['ppgpp_hill_rpos']
    rpos_deg_exp = params['rpos_deg_exponential']
    rpos_deg_stat = params['rpos_deg_stationary']
    crl_synth_rate = params['crl_synthesis_rate']
    nutrient_depletion_rate = params['nutrient_depletion_rate']

    # Ensure non-negative concentrations
    ppGpp = max(0, ppGpp)
    RpoS = max(0, RpoS)
    RpoD = max(0, RpoD)
    Crl = max(0, Crl)
    nutrients = max(0, nutrients)
    growth_rate = max(0.05, growth_rate)

    # 1. Nutrient depletion dynamics (exponential decay)
    dNutrients_dt = -nutrient_depletion_rate * nutrients

    # 2. Growth rate (proportional to nutrients, with floor)
    nutrient_effect = nutrients / (nutrients + 100)  # Michaelis-Menten
    target_growth = 1.0 * nutrient_effect
    dGrowth_dt = (target_growth - growth_rate) / 50  # Relaxation dynamics

    # 3. ppGpp synthesis/degradation via SpoT
    if growth_rate < growth_threshold:
        # Slow growth → synthetase activity
        ppgpp_synthesis = spot_synth_rate
        ppgpp_degradation = 0
    else:
        # Fast growth → hydrolase activity
        ppgpp_synthesis = 0
        ppgpp_degradation = spot_deg_rate

    dppGpp_dt = ppgpp_synthesis - ppgpp_degradation

    # 4. RpoS synthesis (ppGpp-activated)
    ppGpp_conc = ppGpp / (AVOGADRO * volume) * 1e9  # Convert to nM
    ppGpp_activation = (ppGpp_conc ** ppgpp_hill) / (ppgpp_K ** ppgpp_hill + ppGpp_conc ** ppgpp_hill)
    rpos_synthesis = rpos_basal + (rpos_max - rpos_basal) * ppGpp_activation

    # 5. RpoS degradation (growth-dependent)
    if growth_rate < growth_threshold:
        rpos_deg = rpos_deg_stat
    else:
        rpos_deg = rpos_deg_exp

    # Crl protection (reduces degradation)
    crl_protection = 1.0 / (1.0 + 0.01 * Crl)
    rpos_degradation = rpos_deg * RpoS * crl_protection

    dRpoS_dt = rpos_synthesis - rpos_degradation

    # 6. RpoD is constant (housekeeping sigma factor)
    dRpoD_dt = 0

    # 7. Crl synthesis (activated in stationary phase)
    if growth_rate < growth_threshold:
        crl_synthesis = crl_synth_rate
    else:
        crl_synthesis = 0

    dCrl_dt = crl_synthesis

    # Return derivatives
    dydt = [dppGpp_dt, dRpoS_dt, dRpoD_dt, dCrl_dt, dNutrients_dt, dGrowth_dt]

    return dydt


# ============================================================================
# Simulation Functions
# ============================================================================

def run_ode_simulation(duration=2400, dt=40):
    """
    Run sigma factor competition simulation using ODE integration.

    Args:
        duration: Total simulation time (seconds)
        dt: Output time step (seconds)

    Returns:
        DataFrame with simulation results
    """
    print("=" * 80)
    print("Sigma Factor Competition - ODE Integration")
    print("=" * 80)
    print(f"\nSimulation parameters:")
    print(f"  Duration: {duration / 60:.1f} minutes")
    print(f"  Output time step: {dt} seconds")

    # Initialize controller for sigma competition calculations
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

    # ODE parameters
    params = {
        'volume': 1e-15,  # L
        'rnap_core': 1000,  # molecules
        'spot_synthesis_rate': 100.0,
        'spot_degradation_rate': 50.0,
        'growth_rate_threshold': 0.5,
        'rpos_basal_synthesis': 1.0,
        'rpos_max_synthesis': 10.0,
        'ppgpp_K_rpos': 100.0,
        'ppgpp_hill_rpos': 2.0,
        'rpos_deg_exponential': 0.1,
        'rpos_deg_stationary': 0.01,
        'crl_synthesis_rate': 0.3,
        'nutrient_depletion_rate': 0.002,  # Adjustable depletion rate
    }

    # Initial conditions
    # y = [ppGpp, RpoS, RpoD, Crl, Nutrients, Growth_rate]
    y0 = [
        10,  # ppGpp (molecules)
        50,  # RpoS (molecules)
        2000,  # RpoD (molecules)
        20,  # Crl (molecules)
        1000,  # Nutrients (arbitrary units)
        1.0,  # Growth rate (h^-1)
    ]

    # Time points for output
    t = np.arange(0, duration + dt, dt)

    print("\nIntegrating ODEs...")

    # Solve ODE system using odeint
    solution = odeint(sigma_competition_odes, y0, t, args=(params,))

    print("✓ ODE integration completed successfully!")

    # Extract solution components
    ppGpp = solution[:, 0]
    RpoS = solution[:, 1]
    RpoD = solution[:, 2]
    Crl = solution[:, 3]
    nutrients = solution[:, 4]
    growth_rate = solution[:, 5]

    # Calculate sigma competition at each time point
    sigma70_frac = np.zeros(len(t))
    sigmaS_frac = np.zeros(len(t))
    E_sigma70 = np.zeros(len(t))
    E_sigmaS = np.zeros(len(t))
    ppGpp_conc = np.zeros(len(t))

    for i in range(len(t)):
        crl_present = Crl[i] > 10
        competition = controller.calculate_sigma_competition(
            params['rnap_core'], RpoD[i], RpoS[i], crl_present=crl_present
        )
        sigma70_frac[i] = competition['f_sigma70']
        sigmaS_frac[i] = competition['f_sigmaS']
        E_sigma70[i] = competition['E_sigma70']
        E_sigmaS[i] = competition['E_sigmaS']
        ppGpp_conc[i] = ppGpp[i] / (AVOGADRO * params['volume']) * 1e9  # nM

    # Create DataFrame
    df = pd.DataFrame({
        'time': t,
        'time_min': t / 60,
        'ppgpp': ppGpp,
        'ppgpp_conc': ppGpp_conc,
        'rpos': RpoS,
        'rpod': RpoD,
        'crl': Crl,
        'nutrients': nutrients,
        'growth_rate': growth_rate,
        'sigma70_frac': sigma70_frac,
        'sigmaS_frac': sigmaS_frac,
        'E_sigma70': E_sigma70,
        'E_sigmaS': E_sigmaS,
    })

    return df


# ============================================================================
# Plotting Functions
# ============================================================================

def plot_ode_results(df, output_dir):
    """Plot ODE simulation results."""

    print("\nGenerating plots...")

    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.3)

    # Plot 1: Environmental conditions
    ax1 = fig.add_subplot(gs[0, 0])
    ax1_twin = ax1.twinx()
    l1 = ax1.plot(df['time_min'], df['growth_rate'], 'b-', linewidth=2.5, label='Growth Rate')
    l2 = ax1_twin.plot(df['time_min'], df['nutrients'], 'g-', linewidth=2.5, label='Nutrients')
    ax1.set_xlabel('Time (min)', fontsize=11)
    ax1.set_ylabel('Growth Rate (h⁻¹)', fontsize=11, color='b')
    ax1_twin.set_ylabel('Nutrients (AU)', fontsize=11, color='g')
    ax1.set_title('Environmental Conditions (ODE)', fontsize=12, fontweight='bold')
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
    ax2.set_title('ppGpp Accumulation (ODE)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # Plot 3: RpoS dynamics
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(df['time_min'], df['rpos'], 'purple', linewidth=2.5)
    ax3.fill_between(df['time_min'], df['rpos'], alpha=0.3, color='purple')
    ax3.set_xlabel('Time (min)', fontsize=11)
    ax3.set_ylabel('RpoS (molecules)', fontsize=11)
    ax3.set_title('RpoS Accumulation (ODE)', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)

    # Plot 4: Sigma competition
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(df['time_min'], df['sigma70_frac'], 'g-', linewidth=2.5, label='σ70 (RpoD)')
    ax4.plot(df['time_min'], df['sigmaS_frac'], 'm-', linewidth=2.5, label='σS (RpoS)')
    ax4.fill_between(df['time_min'], df['sigma70_frac'], alpha=0.2, color='green')
    ax4.fill_between(df['time_min'], df['sigmaS_frac'], alpha=0.2, color='magenta')
    ax4.set_xlabel('Time (min)', fontsize=11)
    ax4.set_ylabel('Fraction of Core RNAP', fontsize=11)
    ax4.set_title('Sigma Factor Competition (ODE)', fontsize=12, fontweight='bold')
    ax4.legend(loc='best')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(-0.05, 1.05)

    # Plot 5: Competition ratio
    ax5 = fig.add_subplot(gs[2, 0])
    ratio = df['sigmaS_frac'] / (df['sigma70_frac'] + 1e-10)
    ax5.plot(df['time_min'], ratio, 'orange', linewidth=2.5)
    ax5.fill_between(df['time_min'], ratio, alpha=0.3, color='orange')
    ax5.set_xlabel('Time (min)', fontsize=11)
    ax5.set_ylabel('σS / σ70 Ratio', fontsize=11)
    ax5.set_title('Dominance Ratio (ODE)', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    ax5.set_yscale('log')
    ax5.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='Equal Competition')
    ax5.legend()

    # Plot 6: Regulatory molecules
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.plot(df['time_min'], df['crl'], 'cyan', linewidth=2.5, label='Crl')
    ax6.plot(df['time_min'], df['ppgpp_conc'], 'red', linewidth=2.5, label='ppGpp (nM)')
    ax6.set_xlabel('Time (min)', fontsize=11)
    ax6.set_ylabel('Concentration', fontsize=11)
    ax6.set_title('Regulatory Molecules (ODE)', fontsize=12, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    plt.suptitle('Sigma Factor Competition - ODE Integration Analysis',
                 fontsize=14, fontweight='bold', y=0.995)

    output_path = os.path.join(output_dir, 'sigma_competition_ode.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Plot saved: {output_path}")
    plt.close()


def main():
    """Main execution function."""

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Run ODE simulation for 40 minutes
    df = run_ode_simulation(duration=2400, dt=40)

    # Plot results
    plot_ode_results(df, OUTPUT_DIR)

    # Save data
    csv_path = os.path.join(OUTPUT_DIR, 'ode_simulation_data.csv')
    df.to_csv(csv_path, index=False)
    print(f"✓ Data saved: {csv_path}")

    # Print summary
    print("\n" + "=" * 80)
    print("ODE Simulation Summary")
    print("=" * 80)
    print(f"\nFinal values (t = {df['time_min'].max():.1f} min):")
    print(f"  ppGpp: {df['ppgpp'].iloc[-1]:.0f} molecules")
    print(f"  RpoS: {df['rpos'].iloc[-1]:.0f} molecules")
    print(f"  σS fraction: {df['sigmaS_frac'].iloc[-1]:.3f}")
    print(f"  Growth rate: {df['growth_rate'].iloc[-1]:.3f} h⁻¹")
    print("=" * 80)


if __name__ == "__main__":
    main()