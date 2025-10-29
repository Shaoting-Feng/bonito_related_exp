#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute utility from per-question quality scores for each method and write 3 CSVs for alpha in {0.1, 1, 10}.

Expected input CSV columns (at minimum):
  - length (per row)
  - answer columns for methods, shaped like:
      base_answer1..base_answer43
      duo_0p75_answer1..answer43, duo_0p5_..., duo_0p25_...
      kvzip_0p7_..., kvzip_0p5_..., kvzip_0p3_...
Where each cell already contains a *quality score* (e.g., ROUGE-L in [0,1]).

Utility per question:
    size        = length * (1 - rate)         # base has rate = 0
    norm_len    = size / MAX_SIZE
    utility     = alpha * ROUGEL - norm_len

GLOBAL MAX_SIZE: the maximum 'length' across the entire CSV.

For each alpha in {0.1, 1, 10}, we replace the *quality score* in every *_answer{j} column with its utility and
write a CSV alongside the input file with suffix: .alpha{alpha}.utility.csv
We also print per-method averages for quick inspection.
"""
import argparse
import os
import re
from typing import Dict

import numpy as np
import pandas as pd


ANSWER_RE = re.compile(r"^(?P<prefix>(?:base|duo|kvzip))(?:_(?P<rate>[\d]+p[\d]+))?_answer(?P<q>\d+)$")

def parse_rate(token: str) -> float:
    """
    Parse rate tokens like '0p75' -> 0.75, '0p5' -> 0.5, '0p3' -> 0.3
    """
    if token is None:
        return 0.0  # base rate
    # turn '0p75' -> '0.75'
    return float(token.replace('p', '.'))

def find_answer_columns(df: pd.DataFrame) -> Dict[str, float]:
    """
    Return mapping: column_name -> rate
    """
    col2rate: Dict[str, float] = {}
    for col in df.columns:
        m = ANSWER_RE.match(col)
        if m:
            rate = parse_rate(m.group("rate"))
            col2rate[col] = rate
    if not col2rate:
        raise ValueError("No *_answer{j} columns found. Make sure your CSV columns follow the expected pattern.")
    return col2rate

def per_method_key(colname: str) -> str:
    """
    Normalize a column into its method key (without question index), e.g.:
      'base_answer7'        -> 'base'
      'duo_0p5_answer12'    -> 'duo_0p5'
      'kvzip_0p3_answer2'   -> 'kvzip_0p3'
    """
    m = ANSWER_RE.match(colname)
    assert m
    prefix = m.group("prefix")
    rate = m.group("rate")
    return prefix if rate is None else f"{prefix}_{rate}"

def compute_utilities(df: pd.DataFrame, alphas=(0.1, 1.0, 10.0)):
    if "length" not in df.columns:
        raise ValueError("Missing required column: 'length'")
    col2rate = find_answer_columns(df)
    max_size = float(df["length"].max())

    out_by_alpha = {}
    for a in alphas:
        g = df.copy()
        # operate only on answer columns; leave all others intact
        for col, rate in col2rate.items():
            # length is per-row; broadcast safely
            size = g["length"] * (1.0 - rate)
            norm_len = size / max_size

            # quality could be non-numeric; coerce to float
            q = pd.to_numeric(g[col], errors="coerce")
            util = a * q - norm_len

            # if q is NaN (missing), keep as NaN to avoid inventing utility
            g[col] = util

        out_by_alpha[a] = g
    return out_by_alpha

def summarize_means(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute averages per *method* (across questions), e.g. one row per:
      base, duo_0p75, duo_0p5, duo_0p25, kvzip_0p7, kvzip_0p5, kvzip_0p3
    """
    col2rate = find_answer_columns(df)
    # collect columns by method key
    groups = {}
    for col in col2rate.keys():
        key = per_method_key(col)
        groups.setdefault(key, []).append(col)
    rows = []
    for key, cols in sorted(groups.items()):
        mean_val = pd.to_numeric(df[cols].stack(), errors="coerce").mean()
        rows.append({"method": key, "mean": mean_val})
    return pd.DataFrame(rows).sort_values("method").reset_index(drop=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Input CSV path.")
    ap.add_argument("--alphas", nargs="*", type=float, default=[0.1, 1.0, 10.0],
                    help="One or more alpha values. Default: 0.1 1 10")
    ap.add_argument("--outdir", default=None, help="Output directory. Default: same as input file.")
    args = ap.parse_args()

    in_csv = args.in_csv
    outdir = args.outdir or os.path.dirname(os.path.abspath(in_csv)) or "."
    os.makedirs(outdir, exist_ok=True)

    df = pd.read_csv(in_csv, low_memory=False)

    # Compute and write outputs
    outs = compute_utilities(df, alphas=tuple(args.alphas))
    for a, g in outs.items():
        base, ext = os.path.splitext(os.path.basename(in_csv))
        out_csv = os.path.join(outdir, f"{base}.alpha{a:g}.utility.csv")
        g.to_csv(out_csv, index=False)
        print(f"[WROTE] {out_csv}")

        # Show per-method means for this alpha
        means = summarize_means(g)
        print(f"\n[MEANS] alpha={a:g}")
        print(means.to_string(index=False))

if __name__ == "__main__":
    main()
