import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from config import DATA_DIR

import pandas as pd
import geopandas
import numpy as np
from shapely import wkt
from shapely.geometry import Point

firm_info = pd.read_pickle(str(DATA_DIR / "firm_characteristics.pkl"))
firm_info["geometry"] = firm_info["geometry"].apply(wkt.loads)

floods_file = str(DATA_DIR / "unione.gpkg")
gdf = geopandas.read_file(floods_file)

###### Best of either Headquarter or Operational Unit
firm_info_best_of_hq_ou = geopandas.GeoDataFrame(firm_info[["id_aida", "geometry"]],
                                                 geometry="geometry", crs = "EPSG:4326")

firm_info_best_of_hq_ou = geopandas.sjoin(firm_info_best_of_hq_ou,
                                    gdf[["geometry"]],
                                    predicate="within", how="left")
firm_info_best_of_hq_ou["is_flooded_best_hq_ou"] = firm_info_best_of_hq_ou["index_right"].notna()
firm_info_best_of_hq_ou.drop(columns = "index_right", inplace = True)
print(firm_info_best_of_hq_ou["is_flooded_best_hq_ou"].value_counts())
flooded_best_hq_ou = firm_info_best_of_hq_ou.loc[firm_info_best_of_hq_ou.is_flooded_best_hq_ou == True,
    "id_aida"].tolist()

####### Only Headquarter
firm_info_only_hq = firm_info[["id_aida", "lat", "lng"]].copy()
firm_info_only_hq["geometry"] = firm_info_only_hq.apply(
    lambda row: Point(row["lng"], row["lat"]), axis=1)

firm_info_only_hq = geopandas.GeoDataFrame(firm_info_only_hq[["id_aida", "geometry"]],
     geometry="geometry", crs = "EPSG:4326")

firm_info_only_hq = geopandas.sjoin(firm_info_only_hq,
                                    gdf[["geometry"]],
                                    predicate="within", how="left")
firm_info_only_hq["is_flooded_only_hq"] = firm_info_only_hq["index_right"].notna()
firm_info_only_hq.drop(columns = "index_right", inplace = True)
print(firm_info_only_hq["is_flooded_only_hq"].value_counts())
flooded_only_hq = firm_info_only_hq.loc[firm_info_only_hq.is_flooded_only_hq == True,
    "id_aida"].tolist()
not_flooded_only_hq = firm_info_only_hq.loc[firm_info_only_hq.is_flooded_only_hq != True,
    "id_aida"].tolist()

####### Only Operational Unit
firm_info_only_ou = firm_info[firm_info.geotag_type != "only_lat_lng"][["id_aida", "geometry"]].copy()

firm_info_only_ou = geopandas.GeoDataFrame(firm_info_only_ou,
     geometry="geometry", crs = "EPSG:4326")

firm_info_only_ou = geopandas.sjoin(firm_info_only_ou,
                                    gdf[["geometry"]],
                                    predicate="within", how="left")
firm_info_only_ou["is_flooded_only_ou"] = firm_info_only_ou["index_right"].notna()
firm_info_only_ou.drop(columns = "index_right", inplace = True)
print(firm_info_only_ou["is_flooded_only_ou"].value_counts())
flooded_only_ou = firm_info_only_ou.loc[firm_info_only_ou.is_flooded_only_ou == True,
    "id_aida"].tolist()
not_flooded_only_ou = firm_info_only_ou.loc[firm_info_only_ou.is_flooded_only_ou != True,
    "id_aida"].tolist()


###################
print(f"Nr firms flooded based on best location: {len(flooded_best_hq_ou)}")
print(f"Nr firms flooded based on HQ location: {len(flooded_only_hq)}")
print(f"Nr firms flooded based on OU location: {len(flooded_only_ou)}")
print(f"======================================================")

# check the flooded ids
set_flooded_hq, set_flooded_ou, set_flooded_best = set(flooded_only_hq), set(flooded_only_ou), set(flooded_best_hq_ou)

hq_and_best_flooded = set_flooded_best.intersection(set_flooded_hq)
print(f"Nr firms counted as flooded both in the best location and HQ sample: {len(hq_and_best_flooded)}")

ou_and_best_flooded = set_flooded_best.intersection(set_flooded_ou)
print(f"Nr firms counted as flooded both in the best location and OU sample: {len(ou_and_best_flooded)}")

ou_and_hq_flooded = set_flooded_hq.intersection(set_flooded_ou)
print(f"Nr firms counted as flooded both in the HQ sample and OU sample: {len(ou_and_hq_flooded)}")

###
set_not_flooded_hq, set_not_flooded_ou = set(not_flooded_only_hq), set(not_flooded_only_ou)

flooded_ou_not_hq = set_flooded_ou.intersection(set_not_flooded_hq)
print(f"Nr firms with flooded OU and not flooded HQ: {len(flooded_ou_not_hq)}")

flooded_hq_not_ou = set_flooded_hq.intersection(set_not_flooded_ou)
print(f"Nr firms with flooded HQ and not flooded OU: {len(flooded_hq_not_ou)}")

##############
df_firm = (firm_info_only_hq[["id_aida", "is_flooded_only_hq"]]
           .merge(firm_info_only_ou[["id_aida", "is_flooded_only_ou"]], on = "id_aida", how = 'left'))
df_firm = df_firm.rename(columns = {"is_flooded_only_hq" : "is_hq_flooded",
                                    "is_flooded_only_ou" : "is_ou_flooded"})
df_firm["is_ou_available"] = np.where(df_firm["is_ou_flooded"].isna(), False, True)

df_firm.to_pickle(str(DATA_DIR / "flooding_measures.pkl"))