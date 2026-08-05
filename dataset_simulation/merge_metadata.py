#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("sweep_dir", type=Path)
args = parser.parse_args()
parts = sorted(args.sweep_dir.glob("metadata_*.csv"))
if not parts:
    raise SystemExit(f"No metadata_*.csv files under {args.sweep_dir}")
df = pd.concat([pd.read_csv(path) for path in parts], ignore_index=True)
df = df.drop_duplicates(subset=["object_id", "view_id"], keep="last")
out = args.sweep_dir / "metadata.csv"
df.to_csv(out, index=False)
print(out)
