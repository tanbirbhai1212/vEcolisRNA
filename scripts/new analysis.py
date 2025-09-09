import duckdb
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Create a connection (in-memory DB)
con = duckdb.connect()

# Install and load parquet extension
con.install_extension("parquet")
con.load_extension("parquet")

# Path to the parquet file
parquet_path = "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=0/2529.pq"


def plot_ecocyc_srna_data(parquet_path, ecocyc_id):
    """
    Plot sRNA data from parquet file with EcoCyc ID reference
    """
    # Run SQL using read_parquet function
    df = con.execute(f"SELECT * FROM read_parquet('{parquet_path}')").fetchdf()

    # Print available columns to debug
    print("Available columns:")
    print(df.columns.tolist())

    # Set style for better visualization
    plt.style.use("seaborn-v0_8")

    # Create a figure with subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    # Plot 1: sRNA expression components over time
    srna_columns = [col for col in df.columns if ecocyc_id.lower() in col.lower()]
    if not srna_columns:
        print(f"No columns found containing {ecocyc_id}.")
        # Fallback to RNA-related columns if specific sRNA not found
        srna_columns = [col for col in df.columns if "rna" in col.lower()]
        print("Using RNA-related columns instead:", srna_columns)

    for col in srna_columns:
        try:
            y_data = pd.to_numeric(df[col], errors="coerce")
            x_data = pd.to_numeric(df["time"], errors="coerce")
            if not y_data.isna().all() and not x_data.isna().all():
                ax1.plot(x_data, y_data, label=col.split("__")[-1], alpha=0.7)
        except KeyError as e:
            print(f"Error plotting column {col}: {e}")
            continue

    ax1.set_title(f"sRNA Expression Components Over Time (EcoCyc ID: {ecocyc_id})")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Expression Level")
    ax1.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax1.grid(True)

    # Plot 2: Correlation with other components
    try:
        correlation_cols = srna_columns + [
            col
            for col in df.columns
            if "mass" in col.lower() or "expression" in col.lower()
        ]
        correlation_cols = list(set(correlation_cols))  # Remove duplicates

        if len(correlation_cols) > 1:
            correlation_data = df[correlation_cols].corr()
            sns.heatmap(
                correlation_data,
                ax=ax2,
                cmap="coolwarm",
                annot=True,
                fmt=".2f",
                square=True,
            )
            ax2.set_title(f"Correlation Analysis for {ecocyc_id}")
            plt.xticks(rotation=45, ha="right")
            plt.yticks(rotation=0)
        else:
            ax2.text(
                0.5,
                0.5,
                "Insufficient data for correlation analysis",
                ha="center",
                va="center",
            )
    except Exception as e:
        print(f"Error in correlation analysis: {e}")
        ax2.text(0.5, 0.5, "Error in correlation analysis", ha="center", va="center")

    plt.tight_layout()
    plt.show()


# Now actually call the function with your EcoCyc ID
ecocyc_id = "SRAD-RNA"  # Replace this with your specific EcoCyc ID
plot_ecocyc_srna_data(parquet_path, ecocyc_id)
