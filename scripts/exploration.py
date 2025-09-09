import os
from ecoli.library.sim_data import LoadSimData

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

        # Display the first 10 molecules
        print("\nFirst 10 bulk molecules:")
        for i, molecule in enumerate(bulk_molecule_ids[:20]):
            print(f"{i + 1}. {molecule}")

        # Count molecules by compartment
        compartments = {}
        for molecule in bulk_molecule_ids:
            # Most molecules have compartment in square brackets at the end
            if "[" in molecule and "]" in molecule:
                compartment = molecule[molecule.rfind("[") + 1 : molecule.rfind("]")]
                compartments[compartment] = compartments.get(compartment, 0) + 1
            else:
                compartments["unknown"] = compartments.get("unknown", 0) + 1

        print("\nMolecules by compartment:")
        for compartment, count in sorted(
            compartments.items(), key=lambda x: x[1], reverse=True
        ):
            print(f"  {compartment}: {count} molecules")

        # Try to get RNA counts if available
        try:
            rna_ids = sim_data.process.transcription.rna_data["id"].tolist()
            print(f"\nTotal number of RNA molecules: {len(rna_ids)}")
            print("\nFirst 10 RNA molecules:")
            for i, rna in enumerate(rna_ids[:10]):
                print(f"{i + 1}. {rna}")
        except (AttributeError, KeyError) as e:
            print(f"\nCould not access RNA data: {e}")

        # Try to get protein counts if available
        try:
            protein_ids = sim_data.process.translation.monomer_data["id"].tolist()
            print(f"\nTotal number of protein monomers: {len(protein_ids)}")
            print("\nFirst 10 protein monomers:")
            for i, protein in enumerate(protein_ids[:10]):
                print(f"{i + 1}. {protein}")
        except (AttributeError, KeyError) as e:
            print(f"\nCould not access protein data: {e}")

        # Check if there are unique molecules
        try:
            unique_molecule_ids = (
                sim_data.internal_state.unique_molecule.unique_molecule_masses[
                    "id"
                ].tolist()
            )
            print(f"\nTotal number of unique molecules: {len(unique_molecule_ids)}")
            print("\nFirst 10 unique molecules:")
            for i, molecule in enumerate(unique_molecule_ids[:10]):
                print(f"{i + 1}. {molecule}")
        except (AttributeError, KeyError) as e:
            print(f"\nCould not access unique molecule data: {e}")

        # Create a simple distribution of molecule types
        print("\nAnalyzing molecule types...")
        types = {
            "MONOMER": 0,
            "RNA": 0,
            "CPLX": 0,
            "CPD": 0,  # Compound
            "PD": 0,  # Product
            "Other": 0,
        }

        for molecule in bulk_molecule_ids:
            base_name = molecule.split("[")[0] if "[" in molecule else molecule
            if "MONOMER" in base_name:
                types["MONOMER"] += 1
            elif "RNA" in base_name:
                types["RNA"] += 1
            elif "CPLX" in base_name:
                types["CPLX"] += 1
            elif base_name.startswith("CPD-"):
                types["CPD"] += 1
            elif base_name.startswith("PD"):
                types["PD"] += 1
            else:
                types["Other"] += 1

        print("\nMolecule types distribution:")
        for type_name, count in sorted(types.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(bulk_molecule_ids)) * 100
            print(f"  {type_name}: {count} molecules ({percentage:.1f}%)")

    except Exception as e:
        print(f"Error loading or processing simulation data: {e}")
