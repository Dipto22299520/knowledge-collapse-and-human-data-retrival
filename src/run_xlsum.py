"""XL-Sum replication in two commands (works on Windows and Linux; resumes after a crash).

  python src/run_xlsum.py 1    # data, epoch tuning, baselines, G0 seed 1 -> Gate 1. Stop and read it.
  python src/run_xlsum.py 2    # G1..G5 + H_B for 3 seeds, swaps, repair, figures. Needs a Gate 1 pass.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
env = {**os.environ, "COLLAPSE_DATASET": "xlsum", "PYTHONIOENCODING": "utf-8"}


def go(*args):
    print("\n>>", *args, flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / args[0]), *args[1:]], check=True, env=env, cwd=ROOT)


def main():
    if sys.argv[1:] == ["1"]:
        if not (ROOT / "xlsum/data/raw/xlsum_bengali.csv").exists():
            go("get_xlsum.py")
        if not (ROOT / "xlsum/data/clean.parquet").exists():
            go("audit.py")  # the split itself is in git
        go("run.py", "tune")
        go("run.py", "baselines")
        go("run.py", "g0", "--seed", "1")
    elif sys.argv[1:] == ["2"]:
        for s in ("1", "2", "3"):
            if s != "1":
                go("run.py", "g0", "--seed", s)
            go("run.py", "chain", "--seed", s)
        go("run.py", "swap")
        go("run.py", "cure")
        go("evaluate.py", "collect")
        go("report.py")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
