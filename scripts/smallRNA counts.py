import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Set, Optional
import json
def main_srna_analysis(parquet_path: str):
    """
    Main function to analyze all sRNAs using real knowledge base data
    """
    con = duckdb.connect()
    con.install_extension('parquet')
    con.load_extension('parquet')

    df = con.execute(f"SELECT * FROM read_parquet('{parquet_path}')").fetchdf()

    print("=== sRNA Analysis Report (Using Real Knowledge Base) ===")
    print(f"Dataset shape: {df.shape}")

    # Show available sRNAs from knowledge base
    show_available_srnas()

    # Count total sRNAs
    total_srnas = count_all_srnas_in_ecocyc()
    print(f"\nTotal sRNAs in knowledge base: {total_srnas}")

    # Analyze available sRNAs
    available_srnas = analyze_all_srnas(df)

    # Validate data reliability
    reliability = validate_srna_data_reliability(df)
    print(f"\nData Quality Assessment:")
    print(f"Quality: {reliability['data_quality']}")
    print(f"Missing data points: {reliability['missing_data_points']}")
    print(f"Zero counts: {reliability['zero_counts']}")

    # Create summary table
    summary_table = get_srna_summary_table(df)

    # Check if summary table is empty or missing required columns
    if summary_table.empty:
        print(f"\nNo sRNA data available for analysis.")
        print("This could be due to:")
        print("1. Missing knowledge base file (reconstruction/ecoli/flat/rnas.tsv)")
        print("2. No sRNAs found in the simulation data")
        print("3. Path or file access issues")
        return

    # Check if required columns exist
    required_columns = ['Total_Abundance', 'sRNA_ID', 'Name', 'Type', 'Mean_Count', 'Max_Count']
    missing_columns = [col for col in required_columns if col not in summary_table.columns]

    if missing_columns:
        print(f"\nError: Summary table is missing required columns: {missing_columns}")
        print(f"Available columns: {list(summary_table.columns)}")
        return

    print(f"\nTop 10 sRNAs by abundance:")

    # Safely filter and sort data
    try:
        top_srnas = summary_table[summary_table['Total_Abundance'] > 0].sort_values('Total_Abundance',
                                                                                    ascending=False).head(10)
        if not top_srnas.empty:
            display_columns = ['sRNA_ID', 'Name', 'Type', 'Mean_Count', 'Max_Count']
            # Only show columns that exist
            available_display_columns = [col for col in display_columns if col in top_srnas.columns]
            print(top_srnas[available_display_columns].to_string(index=False))
        else:
            print("No sRNAs with detected expression found")
    except Exception as e:
        print(f"Error processing sRNA data: {e}")
        print("Showing raw summary table structure:")
        print(f"Shape: {summary_table.shape}")
        print(f"Columns: {list(summary_table.columns)}")
        if not summary_table.empty:
            print(summary_table.head())

    # Plot overview (with error handling)
    try:
        plot_all_srnas_overview(df)
    except Exception as e:
        print(f"Warning: Could not generate plots: {e}")

    # Save summary (with error handling)
    try:
        summary_table.to_csv('srna_analysis_summary.csv', index=False)
        print(f"\nSummary saved to: srna_analysis_summary.csv")
        print(f"Total sRNAs in summary: {len(summary_table)}")

        if 'Total_Abundance' in summary_table.columns:
            print(f"sRNAs with expression data: {len(summary_table[summary_table['Total_Abundance'] > 0])}")
        else:
            print("Note: Expression data not available due to missing knowledge base")
    except Exception as e:
        print(f"Warning: Could not save summary file: {e}")


if __name__ == "__main__":
    parquet_path = '/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=0/2529.pq'
    main_srna_analysis(parquet_path)
