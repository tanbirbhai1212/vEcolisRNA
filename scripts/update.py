import duckdb
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import glob
from typing import Dict, List

# Create a connection (in-memory DB)
con = duckdb.connect()

# Install and load parquet extension
con.install_extension("parquet")
con.load_extension("parquet")


def find_parquet_files(base_path: str) -> List[str]:
    """
    Find all parquet files in the vEcoli output directory structure.
    Returns a list of all .pq files found.
    """
    # Look for the correct directory structure
    history_pattern = os.path.join(
        base_path,
        "history",
        "experiment_id=*",
        "variant=*",
        "lineage_seed=*",
        "generation=*",
        "agent_id=*",
        "*.pq",
    )
    parquet_files = glob.glob(history_pattern)

    if not parquet_files:
        # Try alternative pattern without experiment_id
        alt_pattern = os.path.join(
            base_path,
            "history",
            "variant=*",
            "lineage_seed=*",
            "generation=*",
            "agent_id=*",
            "*.pq",
        )
        parquet_files = glob.glob(alt_pattern)

    return sorted(parquet_files)


def load_gene_mapping() -> Dict[str, int]:
    """Load gene mapping from EcoCyc ID to column indices"""
    # This is a placeholder - you'll need to implement actual gene mapping
    # based on your simulation data structure
    return {
        "EG10544": 0,  # Example mapping
        "EG11277": 1,
        "EG10524": 2,
    }


def inspect_data_structure(df: pd.DataFrame) -> List[str]:
    """Inspect the structure of the dataframe and identify array columns"""
    array_columns = []
    print(f"DataFrame shape: {df.shape}")
    print(f"Total columns: {len(df.columns)}")

    # Show first few column names
    print("\nFirst 20 columns:")
    for i, col in enumerate(df.columns[:20]):
        print(f"  {i}: {col}")

    # Look for specific column patterns
    listeners_cols = [col for col in df.columns if col.startswith("listeners__")]
    print(f"\nFound {len(listeners_cols)} listener columns")

    # Check for array-like columns
    for col in df.columns:
        if any(keyword in col for keyword in ["counts", "mass", "concentration"]):
            array_columns.append(col)

    return array_columns


def extract_array_data(data, gene_indices: List[int] = None):
    """
    Safely extract data from array-like columns.
    If data contains arrays, extract specific indices or aggregate.
    """
    try:
        # If data is a pandas Series, get the first non-null value to inspect structure
        if isinstance(data, pd.Series):
            sample_value = None
            for val in data:
                if pd.notna(val):
                    sample_value = val
                    break

            if sample_value is None:
                return np.zeros(len(data))

            # Check if the sample value is array-like
            if hasattr(sample_value, "__len__") and not isinstance(sample_value, str):
                # It's an array-like structure
                if gene_indices is not None:
                    # Extract specific gene indices
                    result = []
                    for val in data:
                        if pd.notna(val) and hasattr(val, "__len__"):
                            try:
                                # Sum the values at specified indices
                                gene_sum = sum(
                                    val[i] for i in gene_indices if i < len(val)
                                )
                                result.append(gene_sum)
                            except (IndexError, TypeError):
                                result.append(0)
                        else:
                            result.append(0)
                    return np.array(result)
                else:
                    # Aggregate entire arrays (sum or mean)
                    result = []
                    for val in data:
                        if pd.notna(val) and hasattr(val, "__len__"):
                            try:
                                result.append(np.sum(val))
                            except (TypeError, ValueError):
                                result.append(0)
                        else:
                            result.append(0)
                    return np.array(result)
            else:
                # It's already scalar data
                return pd.to_numeric(data, errors="coerce").fillna(0).values

        # If it's not a Series, try to convert directly
        return pd.to_numeric(data, errors="coerce").fillna(0).values

    except Exception as e:
        print(f"Error extracting array data: {e}")
        # Return zeros as fallback
        return np.zeros(len(data))


def plot_genes_by_ecocyc_id(
    df: pd.DataFrame, column_name: str, ecocyc_ids: List[str], plot_type: str = "line"
):
    """Plot specific genes by EcoCyc ID"""
    print(f"Plotting genes from column: {column_name}")
    print(f"Plot type: {plot_type}")

    plt.figure(figsize=(12, 8))

    if plot_type == "line":
        if "time" in df.columns:
            time_data = pd.to_numeric(df["time"], errors="coerce").fillna(0).values

            if column_name in df.columns:
                # Load gene mapping to get indices
                gene_mapping = load_gene_mapping()
                gene_indices = [
                    gene_mapping.get(gene_id)
                    for gene_id in ecocyc_ids
                    if gene_id in gene_mapping
                ]
                gene_indices = [idx for idx in gene_indices if idx is not None]

                if gene_indices:
                    # Extract data for specific genes
                    y_data = extract_array_data(df[column_name], gene_indices)
                    plt.plot(time_data, y_data, label=f"Genes: {', '.join(ecocyc_ids)}")
                else:
                    # Fallback: plot aggregate of entire column
                    y_data = extract_array_data(df[column_name])
                    plt.plot(time_data, y_data, label=f"Total {column_name}")
            else:
                # Column doesn't exist, plot zeros
                y_data = np.zeros(len(time_data))
                plt.plot(time_data, y_data, label="No data available")

            plt.xlabel("Time")
            plt.ylabel("Expression Level")
            plt.title(f"Gene Expression Over Time: {', '.join(ecocyc_ids)}")
            plt.legend()
            plt.grid(True, alpha=0.3)
        else:
            print("No time column found for line plot")

    elif plot_type == "heatmap":
        print("Heatmap plotting not fully implemented yet")
        # You can implement heatmap logic here if needed

    plt.tight_layout()
    plt.show()


def compare_genes_rna_protein_by_ecocyc(df: pd.DataFrame, ecocyc_ids: List[str]):
    """Compare RNA vs Protein levels for specific genes"""
    print(f"Comparing RNA vs Protein for genes: {ecocyc_ids}")
    # Placeholder implementation
    pass


def analyze_gene_statistics(df: pd.DataFrame, column_name: str):
    """Analyze gene expression statistics"""
    print(f"Analyzing statistics for column: {column_name}")
    if column_name in df.columns:
        try:
            # Extract numeric data from potentially array-like column
            data = extract_array_data(df[column_name])
            print(f"Mean: {np.mean(data):.2f}")
            print(f"Std: {np.std(data):.2f}")
            print(f"Min: {np.min(data):.2f}")
            print(f"Max: {np.max(data):.2f}")
        except Exception as e:
            print(f"Error analyzing statistics: {e}")
    else:
        print(f"Column {column_name} not found in DataFrame")


if __name__ == "__main__":
    # Base path for output files
    base_output_path = (
        "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation"
    )

    # Find all parquet files
    print("Searching for parquet files...")
    parquet_files = find_parquet_files(base_output_path)

    if not parquet_files:
        print(f"No parquet files found in {base_output_path}")
        print("Please ensure the simulation has been run successfully.")
        print(
            "Try running: uvenv runscripts/workflow.py --config configs/test_installation.json"
        )
        exit(1)

    print(f"Found {len(parquet_files)} parquet files:")
    for i, file in enumerate(parquet_files[:5]):  # Show first 5 files
        print(f"  {i + 1}: {file}")
    if len(parquet_files) > 5:
        print(f"  ... and {len(parquet_files) - 5} more files")

    # Use the first parquet file found
    parquet_path = parquet_files[0]
    print(f"\nUsing file: {parquet_path}")

    # Load data
    print("Loading data...")
    try:
        df = con.execute(f"SELECT * FROM parquet_scan('{parquet_path}')").df()
        print("Data loaded successfully!")
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Trying alternative loading method...")
        try:
            df = con.execute(f"SELECT * FROM read_parquet('{parquet_path}')").fetchdf()
            print("Data loaded successfully with alternative method!")
        except Exception as e2:
            print(f"Failed to load data: {e2}")
            exit(1)

    # Inspect structure
    array_columns = inspect_data_structure(df)

    # Load gene mapping
    print("\n=== Loading Gene Mapping ===")
    gene_mapping = load_gene_mapping()
    print(f"Loaded {len(gene_mapping)} gene mappings")

    # Define example genes to plot
    example_ecocyc_ids = ["EG10544", "EG11277", "EG10524"]

    # Check which of our example genes are available
    print("\n=== Checking Gene Availability ===")
    print(f"Requested genes: {example_ecocyc_ids}")
    available_ids = [gid for gid in example_ecocyc_ids if gid in gene_mapping]
    print(f"Available genes: {available_ids}")

    if available_ids:
        print("\n=== Plotting Specific Genes by EcoCyc ID ===")

        # Plot monomer counts if available
        if "listeners__monomer_counts" in array_columns:
            print(f"Plotting genes: {available_ids}")
            plot_genes_by_ecocyc_id(
                df, "listeners__monomer_counts", available_ids, plot_type="line"
            )

            # Plot as heatmap
            print("\n=== Heatmap View ===")
            plot_genes_by_ecocyc_id(
                df, "listeners__monomer_counts", available_ids, plot_type="heatmap"
            )

            # Compare RNA vs Protein for the same genes
            if "listeners__rna_counts__mRNA_counts" in array_columns:
                print("\n=== RNA vs Protein Comparison ===")
                compare_genes_rna_protein_by_ecocyc(df, available_ids)

        # Analyze gene statistics
        if "listeners__monomer_counts" in array_columns:
            print("\n=== Gene Expression Statistics ===")
            analyze_gene_statistics(df, "listeners__monomer_counts")
    else:
        print(
            "No requested genes found in mapping. Cannot proceed with specific gene analysis."
        )

        # Show some general statistics instead
        if "listeners__monomer_counts" in array_columns:
            print("\n=== General Gene Expression Statistics ===")
            analyze_gene_statistics(df, "listeners__monomer_counts")
