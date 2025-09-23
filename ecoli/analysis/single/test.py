import os
from typing import Any

from duckdb import DuckDBPyConnection
import altair as alt


COLORS_256 = [  # From colorbrewer2.org, qualitative 8-class set 1
    [228, 26, 28],
    [55, 126, 184],
    [77, 175, 74],
    [152, 78, 163],
    [255, 127, 0],
    [255, 255, 51],
    [166, 86, 40],
    [247, 129, 191],
]

COLORS = ["#%02x%02x%02x" % (color[0], color[1], color[2]) for color in COLORS_256]


def plot(
    params: dict[str, Any],
    conn: DuckDBPyConnection,
    history_sql: str,
    config_sql: str,
    success_sql: str,
    sim_data_paths: dict[str, dict[int, str]],
    validation_data_paths: list[str],
    outdir: str,
    variant_metadata: dict[str, dict[int, Any]],
    variant_names: dict[str, str],
):
    # Create output directory if it doesn't exist
    if not os.path.exists(outdir):
        print(f"Output directory '{outdir}' does not exist. Creating it...")
        os.makedirs(outdir, exist_ok=True)
        print(f"✓ Directory created: {outdir}")
    else:
        print(f"✓ Output directory exists: {outdir}")

    # Verify directory is writable
    if not os.access(outdir, os.W_OK):
        print(f"ERROR: Directory '{outdir}' is not writable!")
        return

    alt.data_transformers.disable_max_rows()

    query = f"""
    SELECT time, listeners__growth_limits__ppgpp_conc
    FROM ({history_sql})
    ORDER BY time ASC
    """

    output_df = conn.sql(query).df()
    if output_df.empty:
        print("No data returned from query - exiting early")
        return

    # Convert time from seconds to minutes
    output_df["Time (min)"] = output_df["time"] / 60

    # Create Altair line chart
    chart = (
        alt.Chart(output_df)
        .mark_line()
        .encode(
            x=alt.X("Time (min):Q", title="Time (min)"),
            y=alt.Y(
                "listeners__growth_limits__ppgpp_conc:Q",
                title="ppGpp Concentration (µM)",
            ),
        )
        .properties(
            title="ppGpp Concentration Over Time",
            width=600,
            height=400,
        )
    )

    # Save CSV with verification
    csv_path = os.path.join(outdir, "ppgpp_concentration.csv")
    try:
        output_df.to_csv(csv_path, index=False)
        if os.path.exists(csv_path):
            print(f"✓ CSV saved: {csv_path} ({os.path.getsize(csv_path)} bytes)")
        else:
            print(f"✗ CSV not found after save: {csv_path}")
    except Exception as e:
        print(f"✗ Error saving CSV: {e}")

    # Save HTML with verification
    html_path = os.path.join(outdir, "ppgpp_concentration.html")
    try:
        chart.save(html_path)
        if os.path.exists(html_path):
            file_size = os.path.getsize(html_path)
            print(f"✓ HTML saved: {html_path} ({file_size} bytes)")
        else:
            print(f"✗ HTML not found after save: {html_path}")
    except Exception as e:
        print(f"✗ Error saving HTML: {e}")
