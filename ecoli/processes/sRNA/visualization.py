# visualization.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from utils import DataAnalyzer


class RpoSVisualizer:
    """
    Class for visualizing RpoS regulation simulation results.

    This class provides various plotting functions to visualize the
    dynamics of sRNA regulation of RpoS translation.
    """

    def __init__(self, data):
        """Initialize with simulation data."""
        self.data = data
        self.analyzer = DataAnalyzer(data)

    def plot_srna_dynamics(self, figsize=(12, 8)):
        """Plot the dynamics of sRNAs over time."""
        fig, ax = plt.subplots(figsize=figsize)

        # Get all sRNAs
        srnas = []
        for timepoint, state in self.data.items():
            if timepoint == 0 and "cell" in state and "srnas" in state["cell"]:
                srnas = list(state["cell"]["srnas"].keys())
                break

        for srna in srnas:
            times, values = self.analyzer.get_timeseries(["cell", "srnas", srna])
            ax.plot(times, values, label=f"{srna}")

        ax.set_xlabel("Time")
        ax.set_ylabel("sRNA level")
        ax.set_title("sRNA Dynamics")
        ax.legend()

        return fig

    def plot_rpos_regulation(self, figsize=(12, 10)):
        """Plot the complete RpoS regulation process."""
        fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(3, 2, figure=fig)

        # Plot 1: RpoS mRNA and protein levels
        ax1 = fig.add_subplot(gs[0, :])
        times, mrna = self.analyzer.get_timeseries(["cell", "mrnas", "rpoS"])
        times, protein = self.analyzer.get_timeseries(["cell", "proteins", "RpoS"])

        ax1.plot(times, mrna, label="rpoS mRNA")
        ax1.plot(times, protein, label="RpoS protein")
        ax1.set_xlabel("Time")
        ax1.set_ylabel("Level")
        ax1.set_title("RpoS mRNA and Protein Levels")
        ax1.legend()

        # Plot 2: Key regulatory signals
        ax2 = fig.add_subplot(gs[1, 0])
        signals = ["CRP_cAMP", "ArcA~P", "Hfq", "ppGpp"]

        for signal in signals:
            times, values = self.analyzer.get_timeseries(["cell", "signals", signal])
            ax2.plot(times, values, label=signal)

        ax2.set_xlabel("Time")
        ax2.set_ylabel("Signal level")
        ax2.set_title("Regulatory Signals")
        ax2.legend()

        # Plot 3: Translation rate and decay rate
        ax3 = fig.add_subplot(gs[1, 1])
        times, tl_rate = self.analyzer.get_timeseries(
            ["cell", "translation_rates", "rpoS"]
        )
        times, decay_rate = self.analyzer.get_timeseries(
            ["cell", "decay_rates", "rpoS"]
        )

        ax3.plot(times, tl_rate, label="Translation rate")
        ax3.plot(times, decay_rate, label="Decay rate")
        ax3.set_xlabel("Time")
        ax3.set_ylabel("Rate")
        ax3.set_title("RpoS Translation and Decay Rates")
        ax3.legend()

        # Plot 4: Stress response
        ax4 = fig.add_subplot(gs[2, 0])
        stress_types = [
            "oxidative_resistance",
            "osmotic_resistance",
            "acid_resistance",
            "thermal_resistance",
            "starvation_resistance",
        ]

        for stress in stress_types:
            times, values = self.analyzer.get_timeseries(
                ["cell", "stress_response", stress]
            )
            ax4.plot(times, values, label=stress)

        ax4.set_xlabel("Time")
        ax4.set_ylabel("Resistance level")
        ax4.set_title("Stress Resistance")
        ax4.legend()

        # Plot 5: RpoS-regulated genes
        ax5 = fig.add_subplot(gs[2, 1])
        genes = ["katE", "dps", "osmY", "proP"]

        for gene in genes:
            times, values = self.analyzer.get_timeseries(
                ["cell", "stress_response", gene]
            )
            ax5.plot(times, values, label=gene)

        ax5.set_xlabel("Time")
        ax5.set_ylabel("Gene expression")
        ax5.set_title("RpoS-Regulated Genes")
        ax5.legend()

        plt.tight_layout()
        return fig

    def plot_srna_effect_comparison(self, figsize=(10, 8)):
        """Compare the effects of different sRNAs on RpoS translation."""
        fig, ax = plt.subplots(figsize=figsize)

        # Get all sRNAs
        srnas = []
        for timepoint, state in self.data.items():
            if timepoint == 0 and "cell" in state and "srnas" in state["cell"]:
                srnas = list(state["cell"]["srnas"].keys())
                break

        # Calculate correlations between each sRNA and RpoS protein
        correlations = []
        for srna in srnas:
            corr = self.analyzer.calculate_correlation(
                ["cell", "srnas", srna], ["cell", "proteins", "RpoS"]
            )
            correlations.append((srna, corr))

        # Sort by correlation value
        correlations.sort(key=lambda x: abs(x[1]), reverse=True)

        # Plot as bar chart
        srna_names = [item[0] for item in correlations]
        corr_values = [item[1] for item in correlations]

        bars = ax.bar(srna_names, corr_values)

        # Color bars based on positive/negative correlation
        for i, v in enumerate(corr_values):
            if v < 0:
                bars[i].set_color("red")
            else:
                bars[i].set_color("green")

        ax.axhline(y=0, color="k", linestyle="-", alpha=0.3)
        ax.set_xlabel("sRNA")
        ax.set_ylabel("Correlation with RpoS protein")
        ax.set_title("Impact of sRNAs on RpoS Protein Levels")

        return fig

    def plot_stress_response_heatmap(self, figsize=(10, 8)):
        """Plot a heatmap of stress responses over time."""
        # Get stress response types
        stress_types = []
        for timepoint, state in self.data.items():
            if (
                timepoint == 0
                and "cell" in state
                and "stress_response" in state["cell"]
            ):
                for key in state["cell"]["stress_response"].keys():
                    if key.endswith("_resistance"):
                        stress_types.append(key)
                break

        if not stress_types:
            return None

        # Collect data for heatmap
        times = []
        stress_data = {stress: [] for stress in stress_types}

        for timepoint, state in sorted(self.data.items()):
            if "cell" in state and "stress_response" in state["cell"]:
                times.append(timepoint)
                for stress in stress_types:
                    if stress in state["cell"]["stress_response"]:
                        stress_data[stress].append(
                            state["cell"]["stress_response"][stress]
                        )
                    else:
                        stress_data[stress].append(0)

        # Convert to matrix
        data_matrix = np.zeros((len(stress_types), len(times)))
        for i, stress in enumerate(stress_types):
            data_matrix[i, :] = stress_data[stress]

        # Create heatmap
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            data_matrix,
            annot=False,
            cmap="viridis",
            xticklabels=20,
            yticklabels=stress_types,
            ax=ax,
        )

        ax.set_xlabel("Time")
        ax.set_title("Stress Response Dynamics")

        return fig
