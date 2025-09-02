import duckdb
import os
from typing import Any, cast
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Create a connection (in-memory DB)
con = duckdb.connect()

# Install and load parquet extension
con.install_extension('parquet')
con.load_extension('parquet')

# Path to the parquet file
parquet_path = '/Users/nayamatkhantanvir/Documents/code/vEcoli/out/test_installation/history/experiment_id=test_installation/variant=0/lineage_seed=0/generation=1/agent_id=0/2529.pq'

# Run SQL using read_parquet function
df = con.execute(f"SELECT * FROM read_parquet('{parquet_path}')").fetchdf()

# Print available columns
print("Available columns:")
print(df.columns.tolist())

# Set style for better visualization
plt.style.use('seaborn-v0_8')

# Create a figure with subplots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# Plot 1: Mass components over time
mass_columns = [col for col in df.columns if 'mass' in col.lower()]
for col in mass_columns:
    # Convert data to numeric, dropping any non-numeric values
    try:
        y_data = pd.to_numeric(df[col], errors='coerce')
        x_data = pd.to_numeric(df['time'], errors='coerce')
        # Only plot if we have valid data
        if not y_data.isna().all() and not x_data.isna().all():
            ax1.plot(x_data, y_data, label=col.split('__')[-1], alpha=0.7)
    except KeyError as e:
        print(f"Error plotting column {col}: {e}")
        continue
ax1.set_title('Mass Components Over Time')
ax1.set_xlabel('Time')
ax1.set_ylabel('Mass')
ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax1.grid(True)

# Plot 2: Growth Rate Analysis
if 'listeners__mass__dry_mass' in df.columns:
    # Calculate growth rate
    try:
        dry_mass = pd.to_numeric(df['listeners__mass__dry_mass'], errors='coerce')
        time = pd.to_numeric(df['time'], errors='coerce')
        growth_rate = np.gradient(dry_mass, time)
    
        # Create a scatter plot with growth rate
        scatter = ax2.scatter(time, growth_rate, 
                         c=dry_mass,
                         cmap='viridis', 
                         alpha=0.6)
        ax2.set_title('Growth Rate Analysis')
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Growth Rate')
        plt.colorbar(scatter, ax=ax2, label='Dry Mass')
        ax2.grid(True)
    except KeyError as e:
        print(f"Error calculating growth rate: {e}")

plt.tight_layout()
plt.show()