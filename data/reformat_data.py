import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from config import DATA_DIR

import pandas as pd
import numpy as np

raw_file = str(DATA_DIR / "df_matching.csv")

df = pd.read_csv(raw_file, low_memory = False)

company_data = df[df.columns[:24]]
company_data.to_pickle(str(DATA_DIR / "firm_characteristics.pkl"))

df.set_index("id_aida", inplace=True)
panel_data = df[df.columns[23:]].reset_index()
panel_data.drop(columns = ['incorporation_year', 'no_of_available_years'], inplace = True)

# Melt the DataFrame
df_long = panel_data.melt(id_vars=['id_aida'], var_name='metric', value_name='value')

# Extract the year information
df_long['year'] = df_long['metric'].str.extract(r'-(\d+)$').fillna('0').astype(int)
df_long['year'] = 2023 - df_long['year']

# Extract the metric name
df_long['metric'] = df_long['metric'].str.replace(r'_\-?\d*', '', regex=True)

# Pivot to wide format
df_pivot = df_long.pivot_table(index=['id_aida', 'year'], columns='metric', values='value', aggfunc='first').reset_index()
df_pivot.columns.name = None  # Remove the automatic column name
df_pivot.replace('n.a.', np.nan, inplace = True)
df_pivot = df_pivot.astype(float)

df_pivot.to_pickle(str(DATA_DIR / "firms_panel.pkl"))
