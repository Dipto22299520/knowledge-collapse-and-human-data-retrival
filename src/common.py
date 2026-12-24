"""Shared helpers: config, paths, text processing, job bookkeeping."""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
# Workspace: unset = headline study (project root). COLLAPSE_DATASET=xlsum -> everything under xlsum/
# (config, data, runs, outputs, results), so the two studies never mix.
DATASET = os.environ.get("COLLAPSE_DATASET", "").strip()
WORK = ROOT / DATASET if DATASET else ROOT
if not (WORK / "config.yaml").exists():
    raise SystemExit(f"No config.yaml in {WORK}. Check COLLAPSE_DATASET.")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def load_config(path: str | Path = WORK / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def p(*parts) -> Path:
    """Path under the active workspace."""
    return WORK.joinpath(*parts)


# ---------------------------------------------------------------- text

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
# A "word": Bengali block (letters + vowel signs + virama + digits), ZWJ/ZWNJ, Latin, ASCII digits.
WORD_RE = re.compile(r"[ঀ-৿‌‍A-Za-z0-9]+")
# Numbers: Bangla or ASCII digits, optional , or . groups (e.g. ১,২০০ or 3.5)
NUM_RE = re.compile(r"[0-9০-৯]+(?:[.,][0-9০-৯]+)*")
SENT_SPLIT_RE = re.compile(r"(?<=[।!?])\s*|\n+")


def normalize_text(s) -> str:
    from normalizer import normalize  # csebuetnlp/normalizer

    if s is None or (isinstance(s, float) and s != s):
        return ""
    s = normalize(str(s))
    return re.sub(r"\s+", " ", s).strip()


def words(s: str) -> list[str]:
    return WORD_RE.findall(s)


def is_number_token(w: str) -> bool:
    return bool(re.fullmatch(r"[0-9০-৯]+", w))


def content_words(s: str) -> list[str]:
    """Words for vocabulary statistics: no pure-digit tokens (numbers handled separately)."""
    return [w for w in words(s) if not is_number_token(w)]


def numbers(s: str) -> list[str]:
    """Numbers in canonical ASCII form, separators removed (১,২০০ -> 1200)."""
    out = []
    for m in NUM_RE.findall(s):
        n = m.translate(_BN_DIGITS)
        n = n.replace(",", "")
        n = n.rstrip(".")
        if n:
            out.append(n)
    return out


def sentences(s: str) -> list[str]:
    return [x.strip() for x in SENT_SPLIT_RE.split(s) if x and x.strip()]


def ngrams(toks: list[str], n: int) -> list[tuple]:
    return [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]


# ---------------------------------------------------------------- splits

POOLS = ["test", "val", "A", "B", "C", "reserve"]
TRAIN_POOLS = ["A", "B", "C"]


def load_split(name: str) -> list[int]:
    path = p("data", "splits", f"{name}.txt")
    return [int(x) for x in path.read_text(encoding="utf-8").split()]


def assert_no_test_leak(train_ids) -> None:
    """Fails if any test or validation article is in a training set (plan rule 6)."""
    held = set(load_split("test")) | set(load_split("val"))
    bad = held.intersection(train_ids)
    if bad:
        raise RuntimeError(f"LEAK: {len(bad)} test/val ids in training set, e.g. {sorted(bad)[:5]}")


def load_clean():
    import pandas as pd

    df = pd.read_parquet(p("data", "clean.parquet"))
    return df.set_index("id", drop=False)


# ---------------------------------------------------------------- jobs

def is_done(d: Path) -> bool:
    return (Path(d) / "DONE").exists()


def mark_done(d: Path, info: dict | None = None) -> None:
    Path(d).mkdir(parents=True, exist_ok=True)
    with open(Path(d) / "DONE", "w", encoding="utf-8") as f:
        json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), **(info or {})}, f, indent=2)


def guard_not_finished(d: Path) -> None:
    """Never overwrite a finished run (plan rule 5)."""
    if is_done(d):
        raise RuntimeError(f"{d} is finished (DONE exists). Refusing to overwrite.")


@contextmanager
def timed(job: str, **extra):
    """Log real wall time of every job to results/timing.csv (plan rule 8)."""
    start = time.time()
    t0 = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{t0}] START {job}", flush=True)
    yield
    secs = time.time() - start
    path = p("results", "timing.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["job", "start", "seconds", "extra"])
        w.writerow([job, t0, f"{secs:.1f}", json.dumps(extra, ensure_ascii=False)])
    print(f"[{time.strftime('%H:%M:%S')}] END {job} ({secs/60:.1f} min)", flush=True)


def write_jsonl(path: Path, rows, mode="w") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
