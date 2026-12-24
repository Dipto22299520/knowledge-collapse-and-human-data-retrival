"""Download XL-Sum Bengali (csebuetnlp/xlsum, CC BY-NC-SA 4.0) to xlsum/data/raw/xlsum_bengali.csv.

Rows are ordered test, val, train. The audit keeps the first copy of any duplicate,
so duplicates are always dropped from training and never from the official test set.
"""
import os

os.environ["COLLAPSE_DATASET"] = "xlsum"
import pandas as pd
from huggingface_hub import hf_hub_download

from common import p

dest = p("data", "raw", "xlsum_bengali.csv")
if dest.exists():
    raise SystemExit(f"{dest} already there")
parts = []
for hf, name in [("test", "test"), ("validation", "val"), ("train", "train")]:
    f = hf_hub_download("csebuetnlp/xlsum", f"bengali/{hf}/0000.parquet", repo_type="dataset",
                        revision="refs/convert/parquet")
    d = pd.read_parquet(f)
    d["orig_split"] = name
    parts.append(d)
df = pd.concat(parts, ignore_index=True)
df["category"] = "bbc"  # XL-Sum has no category column
dest.parent.mkdir(parents=True, exist_ok=True)
df[["category", "summary", "text", "orig_split", "title", "url"]].to_csv(dest, index=False)
print(df.orig_split.value_counts().to_dict(), "->", dest)
