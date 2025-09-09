import os
from ecoli.library.sim_data import LoadSimData
import pandas as pd
import matplotlib.pyplot as plt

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

        # Extract RNA molecules using multiple methods
        # Method 1: From transcription RNA data (if available)
        rna_from_transcription = []
        try:
            rna_ids = sim_data.process.transcription.rna_data["id"].tolist()
            rna_from_transcription = rna_ids
            print(f"\nRNAs from transcription data: {len(rna_ids)}")
        except (AttributeError, KeyError) as e:
            print(f"\nCould not access transcription RNA data: {e}")

        # Method 2: From bulk molecules with RNA in the name
        rna_from_bulk = []
        for molecule in bulk_molecule_ids:
            if "_RNA" in molecule or "-RNA" in molecule:
                rna_from_bulk.append(molecule)

        print(f"\nRNAs from bulk molecules: {len(rna_from_bulk)}")

        # Method 3: From bulk molecules by type/class
        rna_types = {
            "mRNA": [],
            "tRNA": [],
            "rRNA": [],
            "sRNA": [],
            "miscRNA": [],
            "other_RNA": [],
        }

        for molecule in bulk_molecule_ids:
            if "RNA" in molecule:
                if "TRNA" in molecule:
                    rna_types["tRNA"].append(molecule)
                elif "RRNA" in molecule:
                    rna_types["rRNA"].append(molecule)
                elif (
                    "SRNA" in molecule
                    or molecule.startswith("SR")
                    or "-SR-" in molecule
                ):
                    rna_types["sRNA"].append(molecule)
                elif "MRNA" in molecule:
                    rna_types["mRNA"].append(molecule)
                elif "MISC_RNA" in molecule:
                    rna_types["miscRNA"].append(molecule)
                else:
                    rna_types["other_RNA"].append(molecule)

        # Print summary of RNA types
        print("\nRNA molecules by type:")
        for rna_type, molecules in rna_types.items():
            print(f"  {rna_type}: {len(molecules)} molecules")

        # Combine all RNA molecules from different sources
        all_rnas = set(rna_from_transcription + rna_from_bulk)
        for rna_list in rna_types.values():
            all_rnas.update(rna_list)

        all_rnas = sorted(list(all_rnas))
        print(f"\nTotal unique RNA molecules found: {len(all_rnas)}")

        # Group RNAs by compartment
        rna_by_compartment = {}
        for rna in all_rnas:
            # Extract compartment if available
            if "[" in rna and "]" in rna:
                compartment = rna[rna.rfind("[") + 1 : rna.rfind("]")]
                if compartment not in rna_by_compartment:
                    rna_by_compartment[compartment] = []
                rna_by_compartment[compartment].append(rna)
            else:
                if "unknown" not in rna_by_compartment:
                    rna_by_compartment["unknown"] = []
                rna_by_compartment["unknown"].append(rna)

        print("\nRNA molecules by compartment:")
        for compartment, molecules in rna_by_compartment.items():
            print(f"  {compartment}: {len(molecules)} RNA molecules")

        # Display RNA molecules (all of them or up to a reasonable limit)
        max_to_display = 1000  # Adjust this if you want to see more or fewer

        if len(all_rnas) <= max_to_display:
            print(f"\nAll {len(all_rnas)} RNA molecules:")
            for i, rna in enumerate(all_rnas):
                print(f"{i + 1}. {rna}")
        else:
            print(
                f"\nToo many RNA molecules to display all ({len(all_rnas)}). Showing first {max_to_display}:"
            )
            for i, rna in enumerate(all_rnas[:max_to_display]):
                print(f"{i + 1}. {rna}")

        # Save list to CSV
        try:
            csv_dir = "out/csv"
            os.makedirs(csv_dir, exist_ok=True)

            # Create DataFrame with RNA molecules
            rna_df = pd.DataFrame(all_rnas, columns=["RNA_ID"])

            # Add type information
            def determine_rna_type(rna_id):
                if "TRNA" in rna_id:
                    return "tRNA"
                elif "RRNA" in rna_id:
                    return "rRNA"
                elif "SRNA" in rna_id or rna_id.startswith("SR") or "-SR-" in rna_id:
                    return "sRNA"
                elif "MRNA" in rna_id:
                    return "mRNA"
                elif "MISC_RNA" in rna_id:
                    return "miscRNA"
                else:
                    return "other_RNA"

            rna_df["RNA_Type"] = rna_df["RNA_ID"].apply(determine_rna_type)

            # Add compartment information
            def extract_compartment(rna_id):
                if "[" in rna_id and "]" in rna_id:
                    return rna_id[rna_id.rfind("[") + 1 : rna_id.rfind("]")]
                return "unknown"

            rna_df["Compartment"] = rna_df["RNA_ID"].apply(extract_compartment)

            # Save to CSV
            csv_path = os.path.join(csv_dir, "all_rna_molecules.csv")
            rna_df.to_csv(csv_path, index=False)
            print(f"\nSaved all RNA molecules to {csv_path}")

            # Create a pie chart of RNA types
            try:
                type_counts = rna_df["RNA_Type"].value_counts()
                plt.figure(figsize=(10, 8))
                plt.pie(
                    type_counts,
                    labels=type_counts.index,
                    autopct="%1.1f%%",
                    startangle=90,
                )
                plt.axis("equal")
                plt.title("Distribution of RNA Types")

                # Save the chart
                plots_dir = "out/plots"
                os.makedirs(plots_dir, exist_ok=True)
                pie_chart_path = os.path.join(plots_dir, "rna_types_distribution.png")
                plt.savefig(pie_chart_path, dpi=300)
                print(f"Saved RNA types distribution chart to {pie_chart_path}")
            except Exception as e:
                print(f"Error creating RNA types chart: {e}")

        except Exception as e:
            print(f"Error saving RNA list to CSV: {e}")

    except Exception as e:
        print(f"Error loading or processing simulation data: {e}")
