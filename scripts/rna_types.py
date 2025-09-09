import os
from ecoli.library.sim_data import LoadSimData
import pandas as pd
import matplotlib.pyplot as plt
import re

# Load simulation data
sim_data_default = "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/parca/kb/simData.cPickle"
print(f"Loading simulation data from: {sim_data_default}")

# Check if file exists
if not os.path.exists(sim_data_default):
    print(f"Error: File not found: {sim_data_default}")
else:
    try:
        # Load sim data
        sim_data = LoadSimData(sim_data_default).sim_data

        # Get bulk molecule IDs
        bulk_molecule_ids = sim_data.internal_state.bulk_molecules.bulk_data[
            "id"
        ].tolist()
        print(f"\nTotal number of bulk molecules: {len(bulk_molecule_ids)}")

        # Create directories for output
        csv_dir = "out/csv"
        plots_dir = "out/plots"
        os.makedirs(csv_dir, exist_ok=True)
        os.makedirs(plots_dir, exist_ok=True)

        print("\n==== SEARCHING FOR SMALL RNAs ====")

        # Known patterns for small RNA identification
        small_rna_patterns = [
            r".*SRNA.*",  # Contains SRNA
            r".*_sRNA.*",  # Contains _sRNA
            r".*-sRNA.*",  # Contains -sRNA
            r".*small.*RNA.*",  # Contains small RNA
            r".*ncRNA.*",  # Contains ncRNA (non-coding RNA)
            r".*regulatory.*RNA.*",  # Contains regulatory RNA
            r".*G\d+-\d+.*RNA.*",  # Patterns like G0-#### RNA
            r".*microRNA.*",  # microRNA
            r".*miRNA.*",  # miRNA
            r"SPOT42.*",  # Specific sRNAs
            r"DSRA.*",
            r"OXYS.*",
            r"MICF.*",
            r"MICA.*",
            r"FNRSS.*",
            r"RYBA.*",
            r"RPRAA.*",
            r"GCVB.*",
            r"RYHB.*",
            r"OMRA.*",
            r"OMRB.*",
            r"SGRSS.*",
            r"MICS.*",
        ]

        # Patterns to exclude (to avoid false positives)
        exclude_patterns = [
            r".*RRNA.*",  # Ribosomal RNA
            r".*TRNA.*",  # Transfer RNA
            r".*TMRNA.*",  # Transfer-messenger RNA
            r".*MRNA.*",  # Messenger RNA
        ]

        # Find small RNAs using patterns
        small_rnas = []

        for molecule in bulk_molecule_ids:
            # Skip if it matches an exclude pattern
            if any(
                re.match(pattern, molecule, re.IGNORECASE)
                for pattern in exclude_patterns
            ):
                continue

            # Check if it matches any small RNA pattern
            if any(
                re.match(pattern, molecule, re.IGNORECASE)
                for pattern in small_rna_patterns
            ):
                small_rnas.append(molecule)
                continue

            # Additional checks for common small RNA characteristics
            if "RNA" in molecule:
                # Known small RNA prefixes
                if any(
                    molecule.startswith(prefix)
                    for prefix in [
                        "SR",
                        "GcvB",
                        "Ffs",
                        "ChiX",
                        "GlmZ",
                        "GlmY",
                        "MicA",
                        "RydC",
                    ]
                ):
                    small_rnas.append(molecule)
                    continue

                # Check for small size indicators (small RNAs are typically <500 nucleotides)
                if "SMALL" in molecule.upper() or "MICRO" in molecule.upper():
                    small_rnas.append(molecule)
                    continue

                # Specific gene IDs that encode small RNAs
                if any(
                    gene_id in molecule
                    for gene_id in ["G0-", "EG12", "EG30", "G7", "G6"]
                ):
                    if "_RNA" in molecule or "-RNA" in molecule:
                        small_rnas.append(molecule)
                        continue

        # Additional small RNAs from ID patterns (similar to what's in explore2.py)
        for id_pattern in ["G0-", "G7", "G6", "EG"]:
            pattern_matches = [
                mol
                for mol in bulk_molecule_ids
                if id_pattern in mol
                and "RNA" in mol
                and mol not in small_rnas
                and not any(
                    re.match(pattern, mol, re.IGNORECASE)
                    for pattern in exclude_patterns
                )
            ]
            small_rnas.extend(pattern_matches)

        # Remove duplicates and sort
        small_rnas = sorted(list(set(small_rnas)))

        print(f"\nFound {len(small_rnas)} potential small RNAs in the simulation")

        if len(small_rnas) > 0:
            # Group by compartment
            compartment_counts = {}
            for rna in small_rnas:
                if "[" in rna and "]" in rna:
                    compartment = rna[rna.rfind("[") + 1 : rna.rfind("]")]
                    compartment_counts[compartment] = (
                        compartment_counts.get(compartment, 0) + 1
                    )
                else:
                    compartment_counts["unknown"] = (
                        compartment_counts.get("unknown", 0) + 1
                    )

            print("\nSmall RNAs by compartment:")
            for compartment, count in sorted(
                compartment_counts.items(), key=lambda x: x[1], reverse=True
            ):
                print(f"  {compartment}: {count} small RNAs")

            # Group by naming pattern
            pattern_groups = {
                "G0-series": [],
                "G6/G7-series": [],
                "EG-series": [],
                "Named sRNAs": [],
                "Other": [],
            }

            for rna in small_rnas:
                base_name = rna.split("[")[0] if "[" in rna else rna
                if base_name.startswith("G0-"):
                    pattern_groups["G0-series"].append(rna)
                elif base_name.startswith("G6") or base_name.startswith("G7"):
                    pattern_groups["G6/G7-series"].append(rna)
                elif base_name.startswith("EG"):
                    pattern_groups["EG-series"].append(rna)
                elif any(
                    name in base_name.upper()
                    for name in [
                        "SPOT",
                        "DSR",
                        "OXY",
                        "MIC",
                        "RPR",
                        "GCV",
                        "RYH",
                        "OMR",
                        "SGR",
                    ]
                ):
                    pattern_groups["Named sRNAs"].append(rna)
                else:
                    pattern_groups["Other"].append(rna)

            print("\nSmall RNAs by naming pattern:")
            for pattern, rnas in pattern_groups.items():
                print(f"  {pattern}: {len(rnas)} small RNAs")

            # Display all identified small RNAs
            print("\nAll identified small RNAs:")
            for i, rna in enumerate(small_rnas):
                print(f"{i + 1}. {rna}")

            # Save to CSV with detailed information
            small_rna_df = pd.DataFrame(small_rnas, columns=["small_RNA_ID"])

            # Add compartment information
            def extract_compartment(rna_id):
                if "[" in rna_id and "]" in rna_id:
                    return rna_id[rna_id.rfind("[") + 1 : rna_id.rfind("]")]
                return "unknown"

            small_rna_df["Compartment"] = small_rna_df["small_RNA_ID"].apply(
                extract_compartment
            )

            # Add naming pattern group
            def determine_pattern_group(rna_id):
                base_name = rna_id.split("[")[0] if "[" in rna_id else rna_id
                if base_name.startswith("G0-"):
                    return "G0-series"
                elif base_name.startswith("G6") or base_name.startswith("G7"):
                    return "G6/G7-series"
                elif base_name.startswith("EG"):
                    return "EG-series"
                elif any(
                    name in base_name.upper()
                    for name in [
                        "SPOT",
                        "DSR",
                        "OXY",
                        "MIC",
                        "RPR",
                        "GCV",
                        "RYH",
                        "OMR",
                        "SGR",
                    ]
                ):
                    return "Named sRNAs"
                else:
                    return "Other"

            small_rna_df["Pattern_Group"] = small_rna_df["small_RNA_ID"].apply(
                determine_pattern_group
            )

            # Save to CSV
            csv_path = os.path.join(csv_dir, "small_rna_molecules.csv")
            small_rna_df.to_csv(csv_path, index=False)
            print(f"\nSaved small RNA information to {csv_path}")

            # Create visualization of small RNA distribution
            try:
                # Create pie chart of compartment distribution
                plt.figure(figsize=(10, 8))
                plt.pie(
                    list(compartment_counts.values()),
                    labels=list(compartment_counts.keys()),
                    autopct="%1.1f%%",
                    startangle=90,
                )
                plt.axis("equal")
                plt.title("Small RNA Distribution by Compartment")

                # Save the chart
                pie_chart_path = os.path.join(
                    plots_dir, "small_rna_compartment_distribution.png"
                )
                plt.savefig(pie_chart_path, dpi=300)
                print(f"Saved compartment distribution chart to {pie_chart_path}")

                # Create bar chart of pattern groups
                plt.figure(figsize=(12, 6))
                pattern_counts = [len(rnas) for rnas in pattern_groups.values()]
                plt.bar(pattern_groups.keys(), pattern_counts, color="skyblue")
                plt.xlabel("Pattern Group")
                plt.ylabel("Number of Small RNAs")
                plt.title("Small RNA Distribution by Naming Pattern")
                plt.xticks(rotation=45)
                plt.tight_layout()

                # Save the chart
                bar_chart_path = os.path.join(
                    plots_dir, "small_rna_pattern_distribution.png"
                )
                plt.savefig(bar_chart_path, dpi=300)
                print(f"Saved pattern distribution chart to {bar_chart_path}")

            except Exception as e:
                print(f"Error creating visualization: {e}")

        else:
            print("No small RNAs were identified in the simulation.")

    except Exception as e:
        print(f"Error loading or processing simulation data: {e}")
