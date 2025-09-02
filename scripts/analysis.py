import duckdb
import pandas as pd

# Create a connection (in-memory DB)
con = duckdb.connect()

# Install and load parquet extension
con.install_extension('parquet')
con.load_extension('parquet')

# Path to the parquet file
parquet_path = '/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=0/400.pq'

# Load the data
df = con.execute(f"SELECT * FROM read_parquet('{parquet_path}')").fetchdf()

# Show first 20 rows
print("First 20 rows:")
print(df.head(30))

# If you want to see specific columns only, you can do:
# print(df[['time', 'bulk']].head(20))

# To see all columns but limit display width:
pd.set_option('display.max_columns', None)  # Show all columns
pd.set_option('display.width', None)        # Don't wrap
pd.set_option('display.max_colwidth', 50)   # Limit column width

print("\nFirst 20 rows with all columns:")
print(df.head(20))

print(df[['time', 'bulk']].head(20))

print("\nBulk column structure:")
print(type(df['bulk'].iloc[0]))
print(df['bulk'].iloc[0])

# If bulk is a nested structure, try to display its contents
print("\nBulk column details:")
try:
    # Try different approaches depending on the structure
    if hasattr(df['bulk'].iloc[0], 'keys'):
        # If dictionary-like
        print("Keys in bulk:", df['bulk'].iloc[0].keys())
        for key in df['bulk'].iloc[0].keys():
            print(f"- {key}:", df['bulk'].iloc[0][key])
    elif hasattr(df['bulk'].iloc[0], 'dtype'):
        # If numpy structured array
        print("Fields in bulk:", df['bulk'].iloc[0].dtype.names)
        for name in df['bulk'].iloc[0].dtype.names:
            print(f"- {name}:", df['bulk'].iloc[0][name])
    else:
        # Try to convert to DataFrame if it's a complex object
        bulk_df = pd.DataFrame(df['bulk'].tolist())
        print(bulk_df.head())
except Exception as e:
    print("Error exploring bulk column:", str(e))

    # Alternative approach: print the first few values directly
    print("\nFirst few values in the bulk column:")
    for i in range(min(5, len(df))):
        print(f"Row {i}:", df['bulk'].iloc[i])
