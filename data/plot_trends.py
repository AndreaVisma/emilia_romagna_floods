import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from config import DATA_DIR

import pandas as pd
import numpy as np
import plotly.io as pio
pio.renderers.default = "browser"
import plotly.express as px
import plotly.graph_objects as go

panel = pd.read_pickle(str(DATA_DIR / "firms_panel.pkl"))
panel["year"] = panel.year.astype(int)
firm_info = pd.read_pickle(str(DATA_DIR / "firm_characteristics.pkl"))

panel = panel.merge(firm_info[['id_aida', 'check_within_ispra']], on = 'id_aida')

def calculate_yoy_change(df, metrics, firm_col="id_aida", year_col="year"):
    """
    Calculate Year-over-Year (YoY) percentage change for multiple financial metrics.

    Parameters:
    df (pd.DataFrame): Input panel dataset with firm-level financial data.
    metrics (list): List of metric column names for which to calculate YoY change.
    firm_col (str): Column name that identifies firms.
    year_col (str): Column name representing years.

    Returns:
    pd.DataFrame: Original dataframe with new columns for YoY percentage change.
    """
    df = df.sort_values(by=[firm_col, year_col])  # Ensure proper time series order

    # Calculate pct change for each firm
    for metric in metrics:
        pct_change_col = f"{metric}_pct_change"
        df[pct_change_col] = df.groupby(firm_col)[metric].pct_change() * 100  # Convert to percentage

    return df

# calculate year on year change for every firm
metrics = ["revenue", "employees", "tangible", "intangible", "assets"]  # Define relevant financial variables
panel = calculate_yoy_change(panel, metrics)

# Display sample results
print(panel.head())
### median revenue trend
# List of financial variables to aggregate
metrics = ["revenue", "employees", "tangible", "intangible", "assets"]

# Aggregate data: Mean, Median, 25th & 75th Percentiles
agg_df = panel.groupby("year").agg({
    metric: ["mean", "median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)] for metric in metrics
}).reset_index()

# Rename columns for clarity
agg_df.columns = ["year"] + [f"{metric}_{stat}" for metric in metrics for stat in ["mean", "median", "q25", "q75"]]

# Create the figure
fig = go.Figure()

# Add traces for each metric (mean, median, quartiles)
colors = {"revenue": "blue", "employees": "green", "tangible": "orange",
          "intangible": "purple", "assets": "red"}

for metric in metrics:
    fig.add_trace(go.Scatter(x=agg_df["year"], y=agg_df[f"{metric}_median"],
                             mode="lines", name=f"{metric} (Median)",
                             line=dict(color=colors[metric], width=2)))

    fig.add_trace(go.Scatter(x=agg_df["year"], y=agg_df[f"{metric}_mean"],
                             mode="lines", name=f"{metric} (Mean)",
                             line=dict(color=colors[metric], dash="dash", width=2)))

    fig.add_trace(go.Scatter(x=agg_df["year"], y=agg_df[f"{metric}_q75"],
                             mode="lines", name=f"{metric} (75th Percentile)",
                             line=dict(color=colors[metric], dash="dot", width=1)))

    fig.add_trace(go.Scatter(x=agg_df["year"], y=agg_df[f"{metric}_q25"],
                             mode="lines", name=f"{metric} (25th Percentile)",
                             line=dict(color=colors[metric], dash="dot", width=1)))

# Update layout
fig.update_layout(
    title="Trends of Financial Metrics (Mean, Median, Quartiles)",
    xaxis_title="Year",
    yaxis_title="Value",
    hovermode="x unified",
    template="plotly_white",
    updatemenus=[
        {
            "buttons": [
                {"label": "All Metrics", "method": "update", "args": [{"visible": [True] * len(fig.data)}]},
                *[
                    {
                        "label": metric.capitalize(),
                        "method": "update",
                        "args": [{"visible": [(metric in trace.name) for trace in fig.data]}],
                    }
                    for metric in metrics
                ]
            ],
            "direction": "down",
            "showactive": True,
        }
    ]
)

fig.show()

##########
# include floods check
##########


# Aggregate data separately for flooded (True) & non-flooded (False)
agg_df = panel.groupby(["year", "check_within_ispra"]).agg({
    metric: ["mean", "median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)] for metric in metrics
}).reset_index()

# Rename columns
agg_df.columns = ["year", "check_within_ispra"] + [
    f"{metric}_{stat}" for metric in metrics for stat in ["mean", "median", "q25", "q75"]
]

# Create the figure
fig = go.Figure()

# Define colors for flooded vs. non-flooded
colors = {"True": "red", "False": "blue"}

for metric in metrics:
    for flood_status in [True, False]:
        subset = agg_df[agg_df["check_within_ispra"] == flood_status]

        # Convert boolean to string for color mapping
        flood_label = "Flooded Area" if flood_status else "Non-Flooded Area"
        flood_key = str(flood_status)

        # Median Line
        fig.add_trace(go.Scatter(
            x=subset["year"], y=subset[f"{metric}_median"],
            mode="lines", name=f"{metric} (Median) - {flood_label}",
            line=dict(color=colors[flood_key], width=2)
        ))

        # Mean Line
        fig.add_trace(go.Scatter(
            x=subset["year"], y=subset[f"{metric}_mean"],
            mode="lines", name=f"{metric} (Mean) - {flood_label}",
            line=dict(color=colors[flood_key], dash="dash", width=2)
        ))

        # 25th & 75th Percentiles (shaded area)
        fig.add_trace(go.Scatter(
            x=subset["year"].tolist() + subset["year"].tolist()[::-1],
            y=subset[f"{metric}_q75"].tolist() + subset[f"{metric}_q25"].tolist()[::-1],
            fill="toself", fillcolor=colors[flood_key] if flood_status else "rgba(0, 0, 255, 0.2)",
            line=dict(color="rgba(255,255,255,0)"),  # Hide boundary line
            name=f"{metric} (IQR) - {flood_label}",
            showlegend=False
        ))

# Update layout
fig.update_layout(
    title="Trends of Financial Metrics by Flood Impact (Mean, Median, Quartiles)",
    xaxis_title="Year",
    yaxis_title="Value",
    hovermode="x unified",
    template="plotly_white",
    updatemenus=[
        {
            "buttons": [
                {"label": "All Metrics", "method": "update", "args": [{"visible": [True] * len(fig.data)}]},
                *[
                    {
                        "label": metric.capitalize(),
                        "method": "update",
                        "args": [{"visible": [(metric in trace.name) for trace in fig.data]}],
                    }
                    for metric in metrics
                ]
            ],
            "direction": "down",
            "showactive": True,
        }
    ]
)

fig.show()