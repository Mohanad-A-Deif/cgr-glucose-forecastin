"""Fetch the GlucoBench repository (data + published result logs) next to this code.
The datasets keep their original licences; they are not redistributed in this repository."""
import subprocess, zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE / "GlucoBench"
if not REPO.exists():
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/IrinaStatsLab/GlucoBench", str(REPO)])
if not (REPO / "raw_data").exists():
    zipfile.ZipFile(REPO / "raw_data.zip").extractall(REPO)
print("ready:", sorted(p.name for p in (REPO / "raw_data").glob("*.csv")))
