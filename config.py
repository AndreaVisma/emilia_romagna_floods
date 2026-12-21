"""Project paths. Override DATA_DIR with the environment variable ER_FLOODS_DATA_DIR."""
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("ER_FLOODS_DATA_DIR", r"C:\Data\economic\emilia_romagna"))
RAW_DIR = DATA_DIR / "raw"            # public downloads (ISTAT, Copernicus EMS)
DERIVED_DIR = DATA_DIR / "derived"    # processed tables built by data/ scripts
OUTPUT_DIR = REPO_DIR / "outputs"     # model runs and figures (git-ignored)
CALIBRATION_DIR = REPO_DIR / "model" / "calibration"  # small aggregate JSON targets (no firm-level data)
