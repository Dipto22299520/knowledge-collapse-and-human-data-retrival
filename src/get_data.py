"""Put the Kaggle CSV at data/raw/text_summarization.csv.

  python src/get_data.py                      # download with kagglehub (needs Kaggle login/API token)
  python src/get_data.py --zip archive.zip    # or use a zip you copied over (scp)
"""
import argparse
import shutil
import zipfile
from pathlib import Path

from common import p

DEST = p("data", "raw", "text_summarization.csv")

ap = argparse.ArgumentParser()
ap.add_argument("--zip", default=None)
a = ap.parse_args()
DEST.parent.mkdir(parents=True, exist_ok=True)
if DEST.exists():
    print(f"{DEST} already there"); raise SystemExit
if a.zip:
    with zipfile.ZipFile(a.zip) as z:
        z.extract("text_summarization.csv", DEST.parent)
else:
    import kagglehub
    d = Path(kagglehub.dataset_download("hasanmoni/bengali-text-summarization"))
    src = next(d.rglob("*.csv"))
    shutil.copy(src, DEST)
print(f"ok: {DEST} ({DEST.stat().st_size/1e6:.0f} MB)")
