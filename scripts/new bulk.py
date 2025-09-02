import duckdb
import pandas as pd

# Create a connection (in-memory DB)
con = duckdb.connect()

# Install and load parquet extension
con.install_extension('parquet')
con.load_extension('parquet')

# Path to the parquet file
parquet_path = '/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=0/2529.pq'

# Load the data
df = con.execute(f"SELECT * FROM read_parquet('{parquet_path}')").fetchdf()

# Drop the bulk column
df_without_bulk = df.drop(columns=['bulk'])

# Configure pandas display options
pd.set_option('display.max_columns', None)  # Show all columns
pd.set_option('display.width', None)        # Don't wrap
pd.set_option('display.max_colwidth', 50)   # Limit column width

print("\nFirst 20 rows with all columns except 'bulk':")
print(df_without_bulk.head(20))

# If you want to see the column names:
print("\nAvailable columns:")
print(df_without_bulk.columns.tolist())