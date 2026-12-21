"""Municipality exposure table and firm -> municipality/region assignment.

Inputs (DATA_DIR):
  raw/istat_boundaries/.../Com01012024_g_WGS84.shp   (ISTAT municipalities 2024)
  unione.gpkg                                        (2023 flood extent, Copernicus EMS)
  raw/copernicus_ems/EMSR762/products/...            (Sept 2024 flood extent, optional)
  firm_characteristics.pkl                           (AIDA, HQ lat/lng)

Outputs (DATA_DIR/derived):
  municipalities.parquet  one row per Emilia-Romagna municipality: ISTAT code,
                          name, province, area, flooded area 2023 (and 2024),
                          flooded share, region label used by the model
  firm_regions.parquet    id_aida -> ISTAT municipality code + model region

Model regions (4): flood exposure x settlement type.
  exposure: "exposed" if the 2023 flood extent covers >= EXPOSED_SHARE of the
            municipality's area, else "rest" (18 exposed municipalities with unione.gpkg)
  type:     "urban" if residents on 1 Jan 2023 >= URBAN_POP (ISTAT P2), else "rural"
            (exposed_urban = Ravenna, Forli, Imola, Faenza; rest_urban = Bologna, Modena,
            Parma, Reggio Emilia, Rimini, Ferrara, Piacenza, Cesena, Carpi).
  A population threshold is used instead of Eurostat DEGURBA, which ISTAT does not ship
  with the boundaries; swap in DEGURBA if wanted.

Known gap: unione.gpkg has (almost) no flooded area in Cesena, which flooded
badly on 16-17 May 2023 (Savio). unione looks like a merge of EMS products
(EMSR659 + parts of EMSR664). The EMSR664 product archive cannot be downloaded
automatically (403), so it has to be fetched by hand from the EMS portal.
"""
import sys
import pathlib

import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.validation import make_valid

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from config import DATA_DIR, RAW_DIR, DERIVED_DIR  # noqa: E402

EXPOSED_SHARE = 0.01        # >= 1% of municipal area flooded in May 2023
URBAN_POP = 50_000          # residents, 1 Jan 2023
ER_REGION_CODE = 8          # ISTAT code for Emilia-Romagna
METRIC_CRS = 32632          # UTM 32N, metres


def load_population_2023() -> pd.DataFrame:
    z = RAW_DIR / "istat_demography" / "P2_2023_it_Comuni.zip"
    with zipfile.ZipFile(z) as f:
        name = [n for n in f.namelist() if n.endswith(".csv")][0]
        with f.open(name) as fh:
            df = pd.read_csv(fh, sep=";", skiprows=1, encoding="utf-8-sig", dtype={"Codice comune": str})
    col = [c for c in df.columns if c.startswith("Popolazione censita al 1") and c.endswith("Totale")][0]
    return df.rename(columns={"Codice comune": "pro_com", col: "pop_2023"})[["pro_com", "pop_2023"]]


def load_municipalities() -> gpd.GeoDataFrame:
    shp = next((RAW_DIR / "istat_boundaries").rglob("Com*_WGS84.shp"))
    m = gpd.read_file(shp, encoding="cp1252")  # the .cpg is wrong; names are cp1252
    m = m[m["COD_REG"] == ER_REGION_CODE].copy()
    m = m.rename(columns={"PRO_COM_T": "pro_com", "COMUNE": "comune", "COD_PROV": "cod_prov"})
    m = m[["pro_com", "comune", "cod_prov", "geometry"]].to_crs(METRIC_CRS)
    m["area_km2"] = m.area / 1e6
    return m


def tree_union(geoms):
    """Pairwise union. Avoids shapely.union_all, which fails with shapely 2.0.4 +
    numpy 2.x ('create_collection' ufunc error)."""
    gs = [g.buffer(0) for g in geoms]
    while len(gs) > 1:
        gs = [gs[i].union(gs[i + 1]) if i + 1 < len(gs) else gs[i] for i in range(0, len(gs), 2)]
    return gs[0]


def load_flood(path_or_gdf) -> gpd.GeoSeries:
    g = gpd.read_file(path_or_gdf) if not isinstance(path_or_gdf, gpd.GeoDataFrame) else path_or_gdf
    g = g[g.geometry.notna()].to_crs(METRIC_CRS)
    g["geometry"] = g.geometry.apply(make_valid)
    g = g[g.geom_type.isin(["Polygon", "MultiPolygon", "GeometryCollection"])]
    return gpd.GeoSeries([tree_union(list(g.geometry))], crs=METRIC_CRS)


def ems_2024_extent():
    """Observed flood extent polygons from EMSR762 (if downloaded)."""
    base = RAW_DIR / "copernicus_ems" / "EMSR762" / "products"
    if not base.exists():
        return None
    files = [p for p in base.rglob("*observedEvent*.shp")]
    if not files:
        return None
    parts = []
    for f in files:
        try:
            parts.append(gpd.read_file(f).to_crs(METRIC_CRS))
        except Exception as e:  # noqa: BLE001
            print(f"  skip {f.name}: {e}")
    if not parts:
        return None
    return load_flood(gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=METRIC_CRS))


def flooded_area(muni: gpd.GeoDataFrame, flood: gpd.GeoSeries) -> pd.Series:
    inter = muni.geometry.intersection(flood.iloc[0])
    return inter.area / 1e6


def main():
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    muni = load_municipalities()
    f23 = load_flood(DATA_DIR / "unione.gpkg")
    muni["flood_km2_2023"] = flooded_area(muni, f23)
    muni["flood_share_2023"] = muni.flood_km2_2023 / muni.area_km2
    f24 = ems_2024_extent()
    if f24 is not None:
        muni["flood_km2_2024"] = flooded_area(muni, f24)
        muni["flood_share_2024"] = muni.flood_km2_2024 / muni.area_km2
    muni = muni.merge(load_population_2023(), on="pro_com", how="left")
    exposure = np.where(muni.flood_share_2023 >= EXPOSED_SHARE, "exposed", "rest")
    settlement = np.where(muni.pop_2023 >= URBAN_POP, "urban", "rural")
    muni["area"] = exposure
    muni["region"] = [f"{a}_{b}" for a, b in zip(exposure, settlement)]
    out = pd.DataFrame(muni.drop(columns="geometry"))
    out.to_parquet(DERIVED_DIR / "municipalities.parquet")
    print(out.region.value_counts())
    print(out.sort_values("flood_km2_2023", ascending=False).head(15).to_string())

    # firms -> municipality by HQ point
    fi = pd.read_pickle(DATA_DIR / "firm_characteristics.pkl")[["id_aida", "lat", "lng"]]
    pts = gpd.GeoDataFrame(fi, geometry=gpd.points_from_xy(fi.lng, fi.lat), crs=4326).to_crs(METRIC_CRS)
    j = gpd.sjoin(pts, muni[["pro_com", "region", "geometry"]], predicate="within", how="left")
    j = j.drop_duplicates("id_aida")
    fr = pd.DataFrame(j[["id_aida", "pro_com", "region"]])
    fr["region"] = fr["region"].fillna("outside_ER")
    fr.to_parquet(DERIVED_DIR / "firm_regions.parquet")
    print(fr.region.value_counts())


if __name__ == "__main__":
    main()
