# Loading Simdata to obtain the bulk id labels
from ecoli.library.sim_data import LoadSimData

sim_data_default = "/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/parca/kb/simData.cPickle"
sim_data = LoadSimData(sim_data_default).sim_data
# bulk_molecule_ids = sim_data.internal_state.bulk_molecules.bulk_data["id"].tolist()
bulk_molecule_ids = sim_data.internal_state.unique_molecule.unique_molecule_masses[
    "id"
].tolist()
bulk_molecule_ids = sim_data.internal_state.bulk_molecules.bulk_data[
    "id"
].tolist()  # Model common name with compartments
# %%
import pandas as pd

df1 = pd.DataFrame(bulk_molecule_ids, columns=["bulk_id"])
df1.to_csv("bulk_molecule_ids1.csv", index=False)
