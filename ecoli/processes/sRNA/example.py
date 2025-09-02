import matplotlib.pyplot as plt
from simulation import RpoSSimulation
from visualization import RpoSVisualizer
import numpy as np

def main():
    # Configure and run simulation for different scenarios
    scenarios = [
        'carbon_limitation',
        'oxidative_stress',
        'low_temperature',
        'osmotic_stress'
    ]
    
    results = {}
    
    for scenario in scenarios:
        print(f"Running simulation for scenario: {scenario}")
        
        # Basic configuration
        config = {
            'simulation_time': 500,
            'timestep': 1.0,
            'srna_regulation': {
                'binding_rates': {
                    'ArcZ_rpoS': 0.5,
                    'DsrA_rpoS': 0.6,
                    'RprA_rpoS': 0.4,
                    'OxyS_rpoS': 0.3,
                    'CyaR_rpoS': 0.2,
                }
            },
            'rpos_translation': {
                'transcription_rate': 0.1,
                'translation_rate': 0.2,
                'mrna_decay_rate': 0.05,
                'protein_decay_rate': 0.01,
            }
        }
        
        # Run simulation
        sim = RpoSSimulation(config)
        data = sim.run(scenario)
        
        # Convert data to the format expected by DataAnalyzer if it's not already
        # DataAnalyzer expects a dictionary with timepoints as keys
        if not isinstance(data, dict) or not data:
            print(f"Warning: Simulation for {scenario} returned invalid data format. Skipping visualization.")
            continue
        
        results[scenario] = data
        
        # Visualize results
        visualizer = RpoSVisualizer(data)
        
        # Check if analyzer is properly initialized
        if visualizer.analyzer.data is None:
            print(f"Warning: Data analyzer for {scenario} not properly initialized. Skipping visualization.")
            continue
        
        # Plot and save figures
        try:
            fig1 = visualizer.plot_rpos_regulation()
            fig1.savefig(f"{scenario}_rpos_regulation.png")
            
            fig2 = visualizer.plot_srna_dynamics()
            fig2.savefig(f"{scenario}_srna_dynamics.png")
            
            fig3 = visualizer.plot_stress_response_heatmap()
            if fig3:
                fig3.savefig(f"{scenario}_stress_response.png")
                
            # Add new visualization: sRNA effect comparison
            fig4 = visualizer.plot_srna_effect_comparison()
            if fig4:
                fig4.savefig(f"{scenario}_srna_effect_comparison.png")
                
        except Exception as e:
            print(f"Error during visualization for {scenario}: {e}")
        
        plt.close('all')
    
    # Compare RpoS protein levels across scenarios
    if results:
        plt.figure(figsize=(10, 6))
        for scenario, data in results.items():
            try:
                analyzer = RpoSVisualizer(data).analyzer
                times, protein = analyzer.get_timeseries(['cell', 'proteins', 'RpoS'])
                plt.plot(times, protein, label=scenario)
            except Exception as e:
                print(f"Error plotting comparison for {scenario}: {e}")
        
        plt.xlabel('Time')
        plt.ylabel('RpoS protein level')
        plt.title('Comparison of RpoS Protein Levels Across Different Stress Conditions')
        plt.legend()
        plt.savefig("scenario_comparison.png")
        
        # Add correlation heatmap across scenarios
        plot_signal_correlation_heatmap(results)
        
        # Show plots instead of closing them
        plt.show()
    
    print("Simulation and visualization complete.")

def plot_signal_correlation_heatmap(results):
    """
    Create a heatmap showing the correlation between different signals 
    and RpoS protein levels across all scenarios.
    """
    if not results:
        return
    
    # List of signals to analyze
    signals = [
        'CRP_cAMP', 'ArcA~P', 'Hfq', 'ppGpp', 'OxyR', 
        'RcsB', 'Low_temperature', 'ArcB/ArcA', 'MqsA', 'PhoP'
    ]
    
    # Create a matrix to store correlations
    correlation_matrix = np.zeros((len(signals), len(results)))
    
    # Calculate correlations for each scenario
    for i, (scenario, data) in enumerate(results.items()):
        analyzer = RpoSVisualizer(data).analyzer
        
        for j, signal in enumerate(signals):
            try:
                corr = analyzer.calculate_correlation(
                    ['cell', 'signals', signal],
                    ['cell', 'proteins', 'RpoS']
                )
                correlation_matrix[j, i] = corr
            except Exception:
                # Handle cases where correlation can't be calculated
                correlation_matrix[j, i] = np.nan
    
    # Plot heatmap
    plt.figure(figsize=(12, 8))
    plt.imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
    
    # Add labels
    plt.colorbar(label='Correlation coefficient')
    plt.xticks(range(len(results)), list(results.keys()), rotation=45)
    plt.yticks(range(len(signals)), signals)
    
    plt.title('Correlation Between Signals and RpoS Protein Across Scenarios')
    plt.tight_layout()
    plt.savefig("signal_correlation_heatmap.png")
    plt.show()

if __name__ == "__main__":
    main()