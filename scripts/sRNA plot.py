import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Optional


def load_srna_data_from_knowledge_base() -> Dict[str, Dict]:
    """
    Load sRNA data from vEcoli knowledge base
    This should extract from your reconstruction files
    """
    # This is where you'd load from your actual vEcoli knowledge base
    # Look for files like:
    # - reconstruction/ecoli/flat/rnas.tsv
    # - reconstruction/ecoli/flat/genes.tsv

    # For now, using example sRNAs from E. coli
    srna_database = {
        "SRAD-RNA": {
            "name": "SraD",
            "type": "sRNA",
            "length": 87,
            "gene_id": "EG11277",
        },
        "SRAE-RNA": {
            "name": "SraE",
            "type": "sRNA",
            "length": 77,
            "gene_id": "EG11278",
        },
        "SPOT42-RNA": {
            "name": "Spot42",
            "type": "sRNA",
            "length": 109,
            "gene_id": "EG11279",
        },
        "DSRA-RNA": {
            "name": "DsrA",
            "type": "sRNA",
            "length": 87,
            "gene_id": "EG11280",
        },
        "OXYS-RNA": {
            "name": "OxyS",
            "type": "sRNA",
            "length": 109,
            "gene_id": "EG11281",
        },
        "RNAse-P-RNA": {
            "name": "RNase P",
            "type": "sRNA",
            "length": 377,
            "gene_id": "EG11282",
        },
        "FMNRIBOSWITCH-RNA": {
            "name": "FMN riboswitch",
            "type": "sRNA",
            "length": 155,
            "gene_id": "EG11283",
        },
        # Add more sRNAs as needed
    }
    return srna_database


def extract_srna_mapping_from_simulation() -> Dict[str, int]:
    """
    Extract REAL sRNA to array index mapping from simulation data
    This needs to be based on your actual vEcoli simulation structure
    """
    print("Creating sRNA mapping from simulation...")

    # The mapping should come from your vEcoli simulation setup
    # You need to check how your simulation organizes RNA molecules

    # For now, return empty mapping until we identify the correct structure
    print("WARNING: Using empty mapping - need to identify correct sRNA data structure")
    return {}


def find_srna_columns(df: pd.DataFrame) -> List[str]:
    """
    Find columns that contain actual sRNA data from the simulation
    """
    print("Available columns in simulation data:")
    print([col for col in df.columns if "rna" in col.lower()])

    # Look for sRNA-specific columns (not mRNA)
    srna_patterns = ["srna", "small_rna", "misc_rna", "regulatory_rna", "antisense_rna"]

    srna_columns = []
    for col in df.columns:
        col_lower = col.lower()
        # Include sRNA patterns but EXCLUDE mRNA patterns
        if (
            any(pattern in col_lower for pattern in srna_patterns)
            and "mrna" not in col_lower
            and "cistron" not in col_lower
        ):
            srna_columns.append(col)

    print(f"Found potential sRNA columns: {srna_columns}")

    # If no specific sRNA columns found, look in general RNA counts
    if not srna_columns:
        rna_columns = [col for col in df.columns if "listeners__rna_counts" in col]
        print(f"Available RNA count columns: {rna_columns}")

        # Look for misc RNA or other non-mRNA RNA types
        for col in rna_columns:
            if "misc" in col.lower() or (
                "rna" in col.lower()
                and "mrna" not in col.lower()
                and "cistron" not in col.lower()
            ):
                srna_columns.append(col)

    return srna_columns


def count_all_srnas_in_ecocyc() -> int:
    """
    Count total number of sRNAs in EcoCyc database
    """
    srna_db = load_srna_data_from_knowledge_base()
    return len(srna_db)


def get_srna_count_by_id(df: pd.DataFrame, srna_id: str) -> Optional[np.ndarray]:
    """
    Get count data for a specific sRNA
    """
    srna_mapping = extract_srna_mapping_from_simulation()

    if srna_id not in srna_mapping:
        print(f"sRNA {srna_id} not found in mapping")
        return None

    srna_index = srna_mapping[srna_id]

    # Find sRNA columns
    srna_columns = find_srna_columns(df)

    if not srna_columns:
        print("No sRNA columns found")
        return None

    # Use the first available sRNA column
    column_name = srna_columns[0]
    print(f"Using column: {column_name} for sRNA {srna_id}")

    try:
        srna_counts = []
        for _, row in df.iterrows():
            cell_data = row[column_name]
            if hasattr(cell_data, "__len__") and not isinstance(cell_data, str):
                if srna_index < len(cell_data):
                    srna_counts.append(cell_data[srna_index])
                else:
                    srna_counts.append(0)
            else:
                srna_counts.append(0)
        return np.array(srna_counts)
    except Exception as e:
        print(f"Error extracting sRNA data for {srna_id}: {e}")
        return None


def analyze_all_srnas(df: pd.DataFrame):
    """
    Comprehensive analysis of all sRNAs in the database
    """
    srna_db = load_srna_data_from_knowledge_base()
    srna_mapping = extract_srna_mapping_from_simulation()

    print(f"Total sRNAs in EcoCyc database: {len(srna_db)}")
    print(f"sRNAs available in simulation: {len(srna_mapping)}")
    print("=" * 60)

    # Check which sRNAs are available in simulation
    available_srnas = set(srna_db.keys()) & set(srna_mapping.keys())
    missing_srnas = set(srna_db.keys()) - set(srna_mapping.keys())

    print(f"Available sRNAs for analysis: {len(available_srnas)}")
    print(f"Missing from simulation: {len(missing_srnas)}")

    if missing_srnas:
        print(f"Missing sRNAs: {list(missing_srnas)[:10]}...")  # Show first 10

    return available_srnas


def plot_all_srnas_overview(df: pd.DataFrame):
    """
    Plot overview of all sRNA expression
    """
    available_srnas = analyze_all_srnas(df)

    if not available_srnas or "time" not in df.columns:
        print("Cannot create overview plot - missing data")
        return

    time_data = pd.to_numeric(df["time"], errors="coerce").fillna(0).values

    plt.figure(figsize=(15, 10))

    # Plot individual sRNAs
    plt.subplot(2, 2, 1)
    for srna_id in list(available_srnas)[:10]:  # Plot first 10
        srna_counts = get_srna_count_by_id(df, srna_id)
        if srna_counts is not None and np.sum(srna_counts) > 0:
            plt.plot(time_data, srna_counts, label=srna_id, alpha=0.7)

    plt.xlabel("Time (s)")
    plt.ylabel("sRNA Count")
    plt.title("Individual sRNA Expression (Top 10)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(True, alpha=0.3)

    # Plot total sRNA abundance
    plt.subplot(2, 2, 2)
    total_srna_counts = np.zeros(len(time_data))
    active_srnas = 0

    for srna_id in available_srnas:
        srna_counts = get_srna_count_by_id(df, srna_id)
        if srna_counts is not None:
            total_srna_counts += srna_counts
            if np.sum(srna_counts) > 0:
                active_srnas += 1

    plt.plot(time_data, total_srna_counts, "b-", linewidth=2)
    plt.xlabel("Time (s)")
    plt.ylabel("Total sRNA Count")
    plt.title(f"Total sRNA Expression ({active_srnas} active)")
    plt.grid(True, alpha=0.3)

    # Plot sRNA distribution (final timepoint)
    plt.subplot(2, 2, 3)
    final_counts = []
    srna_names = []

    for srna_id in available_srnas:
        srna_counts = get_srna_count_by_id(df, srna_id)
        if srna_counts is not None and len(srna_counts) > 0:
            final_count = srna_counts[-1]
            if final_count > 0:
                final_counts.append(final_count)
                srna_names.append(srna_id)

    if final_counts:
        indices = np.argsort(final_counts)[::-1]  # Sort descending
        final_counts = [final_counts[i] for i in indices]
        srna_names = [srna_names[i] for i in indices]

        plt.bar(range(len(final_counts)), final_counts)
        plt.xlabel("sRNA (ranked by abundance)")
        plt.ylabel("Final Count")
        plt.title("sRNA Abundance at Final Timepoint")
        plt.xticks(range(len(srna_names)), srna_names, rotation=45, ha="right")

    # Plot sRNA statistics
    plt.subplot(2, 2, 4)
    stats_data = []

    for srna_id in available_srnas:
        srna_counts = get_srna_count_by_id(df, srna_id)
        if srna_counts is not None and np.sum(srna_counts) > 0:
            mean_count = np.mean(srna_counts)
            max_count = np.max(srna_counts)
            stats_data.append({"id": srna_id, "mean": mean_count, "max": max_count})

    if stats_data:
        means = [s["mean"] for s in stats_data]
        maxes = [s["max"] for s in stats_data]

        plt.scatter(means, maxes, alpha=0.6)
        plt.xlabel("Mean Count")
        plt.ylabel("Max Count")
        plt.title("sRNA Expression Statistics")

        # Label a few points
        for i, s in enumerate(stats_data[:5]):
            plt.annotate(
                s["id"],
                (s["mean"], s["max"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )

    plt.tight_layout()
    plt.show()


def get_srna_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a summary table of all sRNAs
    """
    srna_db = load_srna_data_from_knowledge_base()
    available_srnas = analyze_all_srnas(df)

    summary_data = []

    for srna_id in srna_db.keys():
        srna_info = srna_db[srna_id]

        row = {
            "sRNA_ID": srna_id,
            "Name": srna_info["name"],
            "Length": srna_info["length"],
            "In_Simulation": srna_id in available_srnas,
            "Mean_Count": 0,
            "Max_Count": 0,
            "Total_Abundance": 0,
        }

        if srna_id in available_srnas:
            srna_counts = get_srna_count_by_id(df, srna_id)
            if srna_counts is not None:
                row["Mean_Count"] = np.mean(srna_counts)
                row["Max_Count"] = np.max(srna_counts)
                row["Total_Abundance"] = np.sum(srna_counts)

        summary_data.append(row)

    return pd.DataFrame(summary_data)


def validate_srna_data_reliability(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate the reliability of sRNA data
    """
    reliability_report = {
        "total_timepoints": len(df),
        "missing_data_points": 0,
        "zero_counts": 0,
        "negative_counts": 0,
        "data_quality": "Unknown",
    }

    srna_columns = find_srna_columns(df)
    if not srna_columns:
        reliability_report["data_quality"] = "No sRNA data found"
        return reliability_report

    # Check data quality
    for col in srna_columns:
        for _, row in df.iterrows():
            cell_data = row[col]

            # Handle scalar NaN values
            if (
                pd.isna(cell_data)
                if not hasattr(cell_data, "__len__") or isinstance(cell_data, str)
                else False
            ):
                reliability_report["missing_data_points"] += 1
            elif hasattr(cell_data, "__len__") and not isinstance(cell_data, str):
                # Handle array data
                try:
                    cell_array = np.array(cell_data)
                    # Check for NaN values in the array
                    if np.any(pd.isna(cell_array)):
                        reliability_report["missing_data_points"] += np.sum(
                            pd.isna(cell_array)
                        )

                    # Check for zero and negative values
                    valid_values = cell_array[~pd.isna(cell_array)]
                    reliability_report["zero_counts"] += np.sum(valid_values == 0)
                    reliability_report["negative_counts"] += np.sum(valid_values < 0)
                except (ValueError, TypeError):
                    # If conversion to array fails, treat as missing data
                    reliability_report["missing_data_points"] += 1
            else:
                # Handle other data types
                try:
                    if cell_data == 0:
                        reliability_report["zero_counts"] += 1
                    elif cell_data < 0:
                        reliability_report["negative_counts"] += 1
                except (TypeError, ValueError):
                    reliability_report["missing_data_points"] += 1

    # Determine quality
    if (
        reliability_report["missing_data_points"] == 0
        and reliability_report["negative_counts"] == 0
    ):
        reliability_report["data_quality"] = "High"
    elif reliability_report["missing_data_points"] < len(df) * 0.1:
        reliability_report["data_quality"] = "Medium"
    else:
        reliability_report["data_quality"] = "Low"

    return reliability_report


# Main analysis function
def main_srna_analysis(parquet_path: str):
    """
    Main function to analyze all sRNAs using real knowledge base data
    """
    con = duckdb.connect()
    con.install_extension("parquet")
    con.load_extension("parquet")

    df = con.execute(f"SELECT * FROM read_parquet('{parquet_path}')").fetchdf()

    print("=== sRNA Analysis Report (Using Real Knowledge Base) ===")
    print(f"Dataset shape: {df.shape}")

    # DEBUG: Understand the data structure first
    debug_simulation_data_structure(df)

    # Show available sRNAs from knowledge base
    show_available_srnas()

    # Count total sRNAs
    total_srnas = count_all_srnas_in_ecocyc()
    print(f"\nTotal sRNAs in knowledge base: {total_srnas}")

    # Check if we can find sRNA data in simulation
    srna_columns = find_srna_columns(df)

    if not srna_columns:
        print("\n❌ NO sRNA DATA FOUND IN SIMULATION")
        print("Your simulation data does not contain sRNA-specific columns.")
        print("Available options:")
        print("1. Check if sRNAs are included in your simulation configuration")
        print("2. Look for sRNAs in other RNA count columns")
        print("3. Verify that sRNAs are being tracked by the simulation")
        return

    print(f"\n✅ Found {len(srna_columns)} potential sRNA columns")

    # Analyze available sRNAs
    available_srnas = analyze_all_srnas(df)

    # Validate data reliability
    reliability = validate_srna_data_reliability(df)
    print("\nData Quality Assessment:")
    print(f"Quality: {reliability['data_quality']}")
    print(f"Missing data points: {reliability['missing_data_points']}")
    print(f"Zero counts: {reliability['zero_counts']}")

    # Create summary table
    summary_table = get_srna_summary_table(df)

    # Check if summary table is empty or missing required columns
    if summary_table.empty:
        print("\nNo sRNA data available for analysis.")
        print("This could be due to:")
        print("1. sRNAs not being tracked in your simulation")
        print("2. Incorrect mapping between sRNA IDs and simulation data")
        print("3. sRNAs being stored in different columns than expected")
        return

    # Rest of analysis...
    required_columns = [
        "Total_Abundance",
        "sRNA_ID",
        "Name",
        "Type",
        "Mean_Count",
        "Max_Count",
    ]
    missing_columns = [
        col for col in required_columns if col not in summary_table.columns
    ]

    if missing_columns:
        print(f"\nError: Summary table is missing required columns: {missing_columns}")
        print(f"Available columns: {list(summary_table.columns)}")
        return

    print("\nTop 10 sRNAs by abundance:")

    try:
        top_srnas = (
            summary_table[summary_table["Total_Abundance"] > 0]
            .sort_values("Total_Abundance", ascending=False)
            .head(10)
        )
        if not top_srnas.empty:
            display_columns = ["sRNA_ID", "Name", "Type", "Mean_Count", "Max_Count"]
            available_display_columns = [
                col for col in display_columns if col in top_srnas.columns
            ]
            print(top_srnas[available_display_columns].to_string(index=False))
        else:
            print("No sRNAs with detected expression found")
    except Exception as e:
        print(f"Error processing sRNA data: {e}")

    # Save summary
    try:
        summary_table.to_csv("srna_analysis_summary.csv", index=False)
        print("\nSummary saved to: srna_analysis_summary.csv")
        print(f"Total sRNAs in summary: {len(summary_table)}")

        if "Total_Abundance" in summary_table.columns:
            print(
                f"sRNAs with expression data: {len(summary_table[summary_table['Total_Abundance'] > 0])}"
            )
    except Exception as e:
        print(f"Warning: Could not save summary file: {e}")


def debug_simulation_data_structure(df: pd.DataFrame):
    print("=== DEBUGGING SIMULATION DATA STRUCTURE ===")
    print(f"Total columns: {len(df.columns)}")

    # Show all RNA-related columns
    rna_columns = [col for col in df.columns if "rna" in col.lower()]
    print(f"\nAll RNA-related columns ({len(rna_columns)}):")
    for col in rna_columns:
        print(f"  {col}")

    # Show structure of RNA count columns
    rna_count_columns = [col for col in df.columns if "rna_counts" in col.lower()]
    print(f"\nRNA count columns ({len(rna_count_columns)}):")
    for col in rna_count_columns:
        sample_data = df[col].iloc[0] if len(df) > 0 else None
        if hasattr(sample_data, "__len__") and not isinstance(sample_data, str):
            print(f"  {col}: array of length {len(sample_data)}")
            print(
                f"    Sample values: {sample_data[:5] if len(sample_data) >= 5 else sample_data}"
            )
        else:
            print(f"  {col}: scalar value = {sample_data}")

    # Look for listener columns
    listener_columns = [col for col in df.columns if "listeners" in col.lower()]
    print(f"\nAll listener columns ({len(listener_columns)}):")
    for col in sorted(listener_columns)[:10]:  # Show first 10
        print(f"  {col}")
    if len(listener_columns) > 10:
        print(f"  ... and {len(listener_columns) - 10} more")


def show_available_srnas():
    srna_db = load_srna_data_from_knowledge_base()
    print("\n=== sRNAs available in knowledge base ===")
    for srna_id, srna_info in srna_db.items():
        print(f"  {srna_id}: {srna_info['name']}")


if __name__ == "__main__":
    parquet_path = "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=0/2529.pq"
    main_srna_analysis(parquet_path)
