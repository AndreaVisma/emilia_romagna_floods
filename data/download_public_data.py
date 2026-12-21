"""Download the free public data used by the project (no login needed).

Everything is saved under DATA_DIR/raw/<source>/ (outside the repo).

Sources
-------
- ISTAT monthly municipal demographic balance (births, deaths, internal and
  foreign migration), 2019-2025:  https://demo.istat.it  (series D7B)
- ISTAT annual municipal demographic balance at 31 Dec (census-adjusted),
  2019-2025:  https://demo.istat.it  (series P2)
  Note: the post-census series starts in 2019; 2014-2018 is not on the same
  download path and is left out for now.
- ISTAT generalised administrative boundaries, 1 Jan 2024 (municipalities).
- Copernicus EMS Rapid Mapping products:
    EMSR659  Flood in Emilia-Romagna, event 2023-05-02
    EMSR664  Flood in Italy (Emilia-Romagna), event 2023-05-16
    EMSR762  Flood in Emilia-Romagna, event 2024-09-18

Usage:  python data/download_public_data.py [--only istat|boundaries|ems]
"""
import argparse
import json
import sys
import pathlib
import zipfile

import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from config import RAW_DIR  # noqa: E402

YEARS = range(2019, 2026)
ISTAT_MONTHLY = "https://demo.istat.it/data/d7b/Bilancio_demografico_mensile_{y}.zip"
ISTAT_ANNUAL = "https://demo.istat.it/data/p2/P2_{y}_it_Comuni.zip"
BOUNDARIES = ("https://www.istat.it/storage/cartografia/confini_amministrativi/"
              "generalizzati/2024/Limiti01012024_g.zip")
EMS_API = "https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api/public-activations/?code={c}"
EMS_PRODUCTS = "https://rapidmapping.emergency.copernicus.eu/backend/{c}/{c}_products.zip"
EMS_CODES = ["EMSR659", "EMSR664", "EMSR762"]


def fetch(url: str, dest: pathlib.Path, overwrite: bool = False) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not overwrite and dest.stat().st_size > 0:
        print(f"  exists  {dest.name}")
        return dest
    print(f"  get     {url}")
    with requests.get(url, stream=True, timeout=600,
                      headers={"User-Agent": "research-data-download"}) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    print(f"  saved   {dest} ({dest.stat().st_size/1e6:.1f} MB)")
    return dest


def unzip(path: pathlib.Path, into: pathlib.Path) -> None:
    with zipfile.ZipFile(path) as z:
        for m in z.namelist():
            # refuse absolute paths / parent traversal inside archives
            if m.startswith(("/", "\\")) or ".." in pathlib.PurePath(m).parts:
                raise ValueError(f"unsafe member in {path.name}: {m}")
        z.extractall(into)
    # EMS archives contain one zip per AOI/product: extract those too
    for inner in pathlib.Path(into).rglob("*.zip"):
        target = inner.with_suffix("")
        if not target.exists():
            unzip(inner, target)


def get_istat():
    d = RAW_DIR / "istat_demography"
    for y in YEARS:
        fetch(ISTAT_MONTHLY.format(y=y), d / f"Bilancio_demografico_mensile_{y}.zip")
        fetch(ISTAT_ANNUAL.format(y=y), d / f"P2_{y}_it_Comuni.zip")


def get_boundaries():
    d = RAW_DIR / "istat_boundaries"
    z = fetch(BOUNDARIES, d / "Limiti01012024_g.zip")
    unzip(z, d)


def get_ems():
    for c in EMS_CODES:
        d = RAW_DIR / "copernicus_ems" / c
        d.mkdir(parents=True, exist_ok=True)
        meta = requests.get(EMS_API.format(c=c), timeout=120).json()["results"][0]
        (d / f"{c}_activation.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"  {c}: {meta['name']} | event {meta['eventTime']}")
        try:
            z = fetch(EMS_PRODUCTS.format(c=c), d / f"{c}_products.zip")
        except requests.HTTPError as e:
            # e.g. EMSR664: the bundled archive is refused (403) by the S3 bucket
            print(f"  FAILED  {c} products archive: {e.response.status_code}; "
                  f"download per-AOI products from https://rapidmapping.emergency.copernicus.eu/{c}")
            continue
        unzip(z, d / "products")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["istat", "boundaries", "ems"])
    a = ap.parse_args()
    if a.only in (None, "istat"):
        get_istat()
    if a.only in (None, "boundaries"):
        get_boundaries()
    if a.only in (None, "ems"):
        get_ems()
