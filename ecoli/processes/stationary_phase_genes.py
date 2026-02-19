"""
Gene Expression Shift Analysis - Growth vs Survival Genes

This script analyzes and visualizes the transcriptional shift from growth genes
to survival genes during stationary phase entry, tracking:
- Growth genes (ribosomal proteins, RNAP, translation factors)
- Survival genes (stress response, DNA repair, RpoS regulon)
- Sigma factor competition effects on gene expression
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from cycler import cycler

# Import simulation components
from ecoli.processes.transcript_initiation import TranscriptInitiation
from vivarium.core.engine import Engine

# Try importing the custom class
try:
    from ecoli.processes.transcript_initiation_rpos import TranscriptInitiationRpoS
except ImportError:
    print("Warning: TranscriptInitiationRpoS not found, using base TranscriptInitiation")
    TranscriptInitiationRpoS = TranscriptInitiation

# ============================================================================
# Configuration
# ============================================================================

# Color palette
COLORS_256 = [
    [228, 26, 28], [55, 126, 184], [77, 175, 74], [152, 78, 163],
    [255, 127, 0], [255, 255, 51], [166, 86, 40], [247, 129, 191],
]
COLORS = ["#%02x%02x%02x" % (c[0], c[1], c[2]) for c in COLORS_256]

# Gene categories for tracking
GENE_CATEGORIES = {
    # Growth genes (sigma-70 promoters)
    "growth": {
        "ribosomal_proteins": ["rpsA", "rpsB", "rplA", "rplB"],  # Indices 0-3
        "rnap_subunits": ["rpoA", "rpoB", "rpoC"],  # Indices 4-6
        "translation_factors": ["tufA", "fusA"],  # Indices 7-8
    },
    # Survival genes (sigma-S promoters)
    "survival": {
        "stress_response": ["dps", "osmY", "katE"],  # Indices 9-11
        "dna_repair": ["uvrA", "recA"],  # Indices 12-13
        "stationary_regulators": ["rpoS", "crl", "spot"],  # Indices 14-16
    },
}

OUTPUT_DIR = "out/gene_expression_shift_analysis"


# ============================================================================
# Simulation Functions
# ============================================================================

def simulate_process(process, settings):
    """
    Simulate a process using Vivarium engine.
    
    Args:
        process: The process instance to simulate
        settings: Dictionary with initial_state, total_time, and emit_step
        
    Returns:
        Dictionary with simulation data
    """
    initial_state = settings['initial_state']
    total_time = settings['total_time']
    emit_step = settings.get('emit_step', 10)
    
    # Create simulation topology
    simulation = Engine(
        processes={'transcript_initiation': process},
        topology={'transcript_initiation': {
            'environment': ('environment',),
            'bulk': ('bulk',),
            'listeners': ('listeners',),
            'timestep': ('timestep',),
            'promoters': ('promoters',),
            'boundary': ('boundary',),
            'global': ('global',)
        }},
        initial_state=initial_state
    )
    
    # Run simulation
    simulation.update(total_time)
    
    # Get emitted data
    data = simulation.emitter.get_data()
    
    return data


def generate_synthetic_expression_data(total_time, emit_step):
    """
    Generate synthetic gene expression data showing growth-to-survival shift.
    
    Args:
        total_time: Total simulation time (seconds)
        emit_step: Emission interval (seconds)
        
    Returns:
        Dictionary with time-series expression data
    """
    time_points = list(range(0, total_time + 1, emit_step))
    data = {}
    
    for t in time_points:
        progress = t / total_time
        
        # Growth genes: high initially, decrease over time
        ribosomal_proteins = [100 - 80 * progress + np.random.randint(-5, 5) for _ in range(4)]
        rnap_subunits = [80 - 60 * progress + np.random.randint(-5, 5) for _ in range(3)]
        translation_factors = [90 - 70 * progress + np.random.randint(-5, 5) for _ in range(2)]
        
        # Survival genes: low initially, increase over time
        stress_response = [10 + 90 * progress + np.random.randint(-5, 5) for _ in range(3)]
        dna_repair = [5 + 45 * progress + np.random.randint(-3, 3) for _ in range(2)]
        stationary_regulators = [20 + 80 * progress + np.random.randint(-5, 5) for _ in range(3)]
        
        data[t] = {
            "time": t,
            "growth": {
                "ribosomal_proteins": ribosomal_proteins,
                "rnap_subunits": rnap_subunits,
                "translation_factors": translation_factors,
            },
            "survival": {
                "stress_response": stress_response,
                "dna_repair": dna_repair,
                "stationary_regulators": stationary_regulators,
            },
            "sigma_fractions": {
                "sigma70": 1.0 - 0.7 * progress,
                "sigmaS": 0.7 * progress,
            },
        }
    
    return data


# ============================================================================
# Analysis and Plotting
# ============================================================================

def analyze_gene_expression_shift(output_dir=OUTPUT_DIR):
    """
    Run analysis of gene expression shift from growth to survival genes.
    
    Args:
        output_dir: Directory to save output files
    """
    print("=" * 80)
    print("Gene Expression Shift Analysis - Growth vs Survival Genes")
    print("=" * 80)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Step 1: Generate or load expression data
    print("\n[1/4] Generating gene expression data...")
    
    total_time = 600  # 10 minutes
    emit_step = 10
    
    # For demonstration, use synthetic data
    # In production, this would come from actual simulation
    data = generate_synthetic_expression_data(total_time, emit_step)
    
    time_points = sorted(data.keys())
    time_min = np.array(time_points) / 60
    
    print(f"  ✓ Generated data for {len(time_points)} time points")
    print(f"  - Time range: 0 to {time_min[-1]:.2f} minutes")
    
    # Step 2: Extract time series for each gene category
    print("\n[2/4] Extracting gene expression time series...")
    
    expression_data = {
        "time_min": time_min,
        "growth_genes": {},
        "survival_genes": {},
        "sigma_fractions": {"sigma70": [], "sigmaS": []},
    }
    
    # Extract growth gene expression
    for t in time_points:
        for category, genes in data[t]["growth"].items():
            if category not in expression_data["growth_genes"]:
                expression_data["growth_genes"][category] = []
            expression_data["growth_genes"][category].append(np.mean(genes))
    
    # Extract survival gene expression
    for t in time_points:
        for category, genes in data[t]["survival"].items():
            if category not in expression_data["survival_genes"]:
                expression_data["survival_genes"][category] = []
            expression_data["survival_genes"][category].append(np.mean(genes))
    
    # Extract sigma factor fractions
    for t in time_points:
        expression_data["sigma_fractions"]["sigma70"].append(
            data[t]["sigma_fractions"]["sigma70"]
        )
        expression_data["sigma_fractions"]["sigmaS"].append(
            data[t]["sigma_fractions"]["sigmaS"]
        )
    
    # Convert to arrays
    for category in expression_data["growth_genes"]:
        expression_data["growth_genes"][category] = np.array(
            expression_data["growth_genes"][category]
        )
    
    for category in expression_data["survival_genes"]:
        expression_data["survival_genes"][category] = np.array(
            expression_data["survival_genes"][category]
        )
    
    expression_data["sigma_fractions"]["sigma70"] = np.array(
        expression_data["sigma_fractions"]["sigma70"]
    )
    expression_data["sigma_fractions"]["sigmaS"] = np.array(
        expression_data["sigma_fractions"]["sigmaS"]
    )
    
    print(f"  ✓ Extracted {len(expression_data['growth_genes'])} growth gene categories")
    print(f"  ✓ Extracted {len(expression_data['survival_genes'])} survival gene categories")
    
    # Step 3: Create comprehensive visualization
    print("\n[3/4] Creating visualizations...")
    
    plt.rcParams["axes.prop_cycle"] = cycler(color=COLORS)
    plt.rcParams['font.size'] = 10
    
    # Figure: Comprehensive Gene Expression Shift Analysis
    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(4, 2, figure=fig, hspace=0.35, wspace=0.3)
    
    # Plot 1: Growth Genes Expression
    ax1 = fig.add_subplot(gs[0, :])
    for i, (category, values) in enumerate(expression_data["growth_genes"].items()):
        ax1.plot(
            time_min, values, linewidth=2.5, marker='o', markersize=4,
            markevery=max(1, len(time_min) // 10),
            label=category.replace("_", " ").title(), color=COLORS[i % len(COLORS)]
        )
        ax1.fill_between(time_min, values, alpha=0.2, color=COLORS[i % len(COLORS)])
    
    ax1.set_xlabel("Time (min)", fontsize=12)
    ax1.set_ylabel("Expression Level (AU)", fontsize=12)
    ax1.set_title("Growth Genes - σ70 (RpoD) Dependent", fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10, loc='upper right')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.axvline(x=5, color='red', linestyle='--', alpha=0.5, label='Transition Point')
    
    # Plot 2: Survival Genes Expression
    ax2 = fig.add_subplot(gs[1, :])
    for i, (category, values) in enumerate(expression_data["survival_genes"].items()):
        ax2.plot(
            time_min, values, linewidth=2.5, marker='s', markersize=4,
            markevery=max(1, len(time_min) // 10),
            label=category.replace("_", " ").title(), color=COLORS[i % len(COLORS)]
        )
        ax2.fill_between(time_min, values, alpha=0.2, color=COLORS[i % len(COLORS)])
    
    ax2.set_xlabel("Time (min)", fontsize=12)
    ax2.set_ylabel("Expression Level (AU)", fontsize=12)
    ax2.set_title("Survival Genes - σS (RpoS) Dependent", fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10, loc='upper left')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.axvline(x=5, color='red', linestyle='--', alpha=0.5, label='Transition Point')
    
    # Plot 3: Normalized Expression Comparison
    ax3 = fig.add_subplot(gs[2, :])
    
    # Calculate average growth and survival gene expression
    avg_growth = np.mean(
        [values for values in expression_data["growth_genes"].values()], axis=0
    )
    avg_survival = np.mean(
        [values for values in expression_data["survival_genes"].values()], axis=0
    )
    
    # Normalize to initial values
    norm_growth = avg_growth / avg_growth[0] if avg_growth[0] != 0 else avg_growth
    norm_survival = avg_survival / avg_survival[0] if avg_survival[0] != 0 else avg_survival
    
    ax3.plot(
        time_min, norm_growth, linewidth=3, marker='o', markersize=5,
        markevery=max(1, len(time_min) // 10),
        label='Average Growth Genes', color=COLORS[0]
    )
    ax3.plot(
        time_min, norm_survival, linewidth=3, marker='s', markersize=5,
        markevery=max(1, len(time_min) // 10),
        label='Average Survival Genes', color=COLORS[1]
    )
    ax3.fill_between(time_min, norm_growth, alpha=0.2, color=COLORS[0])
    ax3.fill_between(time_min, norm_survival, alpha=0.2, color=COLORS[1])
    
    ax3.set_xlabel("Time (min)", fontsize=12)
    ax3.set_ylabel("Normalized Expression (Fold Change)", fontsize=12)
    ax3.set_title("Transcriptional Shift: Growth vs Survival Gene Expression",
                  fontsize=14, fontweight='bold')
    ax3.legend(fontsize=11, loc='best')
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    ax3.axvline(x=5, color='red', linestyle='--', alpha=0.5)
    
    # Plot 4: Sigma Factor Competition Overlay
    ax4 = fig.add_subplot(gs[3, 0])
    ax4.plot(
        time_min, expression_data["sigma_fractions"]["sigma70"],
        linewidth=2.5, marker='o', markersize=4,
        markevery=max(1, len(time_min) // 10),
        label='σ70 (RpoD) Fraction', color='green'
    )
    ax4.plot(
        time_min, expression_data["sigma_fractions"]["sigmaS"],
        linewidth=2.5, marker='s', markersize=4,
        markevery=max(1, len(time_min) // 10),
        label='σS (RpoS) Fraction', color='magenta'
    )
    ax4.fill_between(
        time_min, expression_data["sigma_fractions"]["sigma70"],
        alpha=0.2, color='green'
    )
    ax4.fill_between(
        time_min, expression_data["sigma_fractions"]["sigmaS"],
        alpha=0.2, color='magenta'
    )
    
    ax4.set_xlabel("Time (min)", fontsize=12)
    ax4.set_ylabel("Sigma Factor Fraction", fontsize=12)
    ax4.set_title("Sigma Factor Competition", fontsize=12, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.set_ylim(-0.05, 1.05)
    
    # Plot 5: Expression Ratio (Survival/Growth)
    ax5 = fig.add_subplot(gs[3, 1])
    
    # Avoid division by zero
    expression_ratio = np.where(
        avg_growth > 0,
        avg_survival / avg_growth,
        0
    )
    
    ax5.plot(
        time_min, expression_ratio, linewidth=2.5, marker='D', markersize=4,
        markevery=max(1, len(time_min) // 10),
        color=COLORS[2]
    )
    ax5.fill_between(time_min, expression_ratio, alpha=0.3, color=COLORS[2])
    
    ax5.set_xlabel("Time (min)", fontsize=12)
    ax5.set_ylabel("Survival/Growth Expression Ratio", fontsize=12)
    ax5.set_title("Gene Expression Reallocation Index", fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3, linestyle='--')
    ax5.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='Equal Expression')
    ax5.legend(fontsize=10)
    
    plt.suptitle(
        "Transcriptional Shift from Growth to Survival Genes During Stationary Phase Entry",
        fontsize=16, fontweight='bold', y=0.995
    )
    
    plot_path = os.path.join(output_dir, "gene_expression_shift1.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: gene_expression_shift1.png")
    plt.close()
    
    # Step 4: Save data files
    print("\n[4/4] Saving data files...")
    
    # Create comprehensive dataframe
    df_data = {"time_min": time_min}
    
    # Add growth genes
    for category, values in expression_data["growth_genes"].items():
        df_data[f"growth_{category}"] = values
    
    # Add survival genes
    for category, values in expression_data["survival_genes"].items():
        df_data[f"survival_{category}"] = values
    
    # Add sigma fractions
    df_data["sigma70_fraction"] = expression_data["sigma_fractions"]["sigma70"]
    df_data["sigmaS_fraction"] = expression_data["sigma_fractions"]["sigmaS"]
    
    # Add derived metrics
    df_data["avg_growth_expression"] = avg_growth
    df_data["avg_survival_expression"] = avg_survival
    df_data["survival_growth_ratio"] = expression_ratio
    
    results_df = pd.DataFrame(df_data)
    
    csv_path = os.path.join(output_dir, "gene_expression_shift_data1.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"  ✓ Saved: gene_expression_shift_data1.csv")
    
    # Summary statistics
    summary_stats = {
        "Category": [],
        "Initial_Expression": [],
        "Final_Expression": [],
        "Fold_Change": [],
        "Direction": [],
    }
    
    # Growth genes summary
    for category, values in expression_data["growth_genes"].items():
        summary_stats["Category"].append(f"Growth: {category}")
        summary_stats["Initial_Expression"].append(values[0])
        summary_stats["Final_Expression"].append(values[-1])
        fc = values[-1] / values[0] if values[0] != 0 else 0
        summary_stats["Fold_Change"].append(fc)
        summary_stats["Direction"].append("Down" if fc < 1 else "Up")
    
    # Survival genes summary
    for category, values in expression_data["survival_genes"].items():
        summary_stats["Category"].append(f"Survival: {category}")
        summary_stats["Initial_Expression"].append(values[0])
        summary_stats["Final_Expression"].append(values[-1])
        fc = values[-1] / values[0] if values[0] != 0 else 0
        summary_stats["Fold_Change"].append(fc)
        summary_stats["Direction"].append("Down" if fc < 1 else "Up")
    
    summary_df = pd.DataFrame(summary_stats)
    
    summary_path = os.path.join(output_dir, "gene_expression_summary1.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"  ✓ Saved: gene_expression_summary1.csv")
    
    # Print summary
    print("\n" + "=" * 80)
    print("Analysis Complete!")
    print("=" * 80)
    print(f"\nResults saved to: {output_dir}/")
    print(f"\nKey Findings:")
    print(f"  - Simulation duration: {time_min[-1]:.2f} minutes")
    print(f"  - Number of time points: {len(time_min)}")
    print(f"\nGene Expression Changes:")
    print(summary_df.to_string(index=False))
    
    print("\n" + "=" * 80)
    
    return results_df, summary_df


if __name__ == "__main__":
    # Run analysis
    results_df, summary_df = analyze_gene_expression_shift()
    
    print("\nFirst 10 time points:")
    print(results_df.head(10))