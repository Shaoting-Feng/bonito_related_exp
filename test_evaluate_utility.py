#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute utility from per-question quality scores for each method and write CSVs for alpha in {0.1, 1, 10}.

Enhancements:
- Supports methods: base, duo, kvzip, keydiff, knorm, snapkv, think
- If --duo-rates is provided, uses per-row Duo *actual* compression rates from
  columns like duo_0p75_ratio_mean / duo_0p5_ratio_mean / duo_0p25_ratio_mean, matched by dataset+index_in_dataset.

Expected input CSV (answers / quality scores in [0,1]):
  - 'length' column (per row)
  - answer columns named like:
      base_answer1..base_answer43
      duo_0p75_answer{j}, duo_0p5_answer{j}, duo_0p25_answer{j}
      kvzip_0p7_answer{j}, kvzip_0p5_answer{j}, kvzip_0p3_answer{j}
      keydiff_*, knorm_*, snapkv_*, think_* (same naming scheme)

Utility per question:
    size        = length * (1 - rate)   # base has rate = 0
    norm_len    = size / MAX_SIZE       # MAX_SIZE = max(length) over the whole CSV
    utility     = alpha * ROUGEL - norm_len

For each alpha in {0.1, 1, 10}, we replace every *_answer{j} cell with its utility and
write <input>.alpha{alpha}.utility.csv; we also print per-method averages.
"""
import argparse
import os
import re
from typing import Dict, Optional

import pandas as pd


# Extend the recognized method prefixes here if you add more:
METHOD_PREFIXES = ("base", "duo", "kvzip", "keydiff", "knorm", "snapkv", "think")

# Example matches:
#   base_answer7
#   duo_0p5_answer12
#   kvzip_0p3_answer2
#   keydiff_0p7_answer10
#   knorm_0p3_answer43
#   snapkv_0p5_answer1
#   think_0p3_answer17
ANSWER_RE = re.compile(
    rf"^(?P<prefix>(?:{'|'.join(METHOD_PREFIXES)}))(?:_(?P<rate>\d+p\d+))?_answer(?P<q>\d+)$"
)

def parse_rate(token: Optional[str]) -> float:
    """
    '0p75' -> 0.75, '0p5' -> 0.5, None -> 0.0 (for base_*).
    """
    if token is None:
        return 0.0
    return float(token.replace('p', '.'))

def find_answer_columns(df: pd.DataFrame) -> Dict[str, float]:
    """
    Return mapping: answer_column_name -> nominal rate (float).
    """
    col2rate: Dict[str, float] = {}
    for col in df.columns:
        m = ANSWER_RE.match(col)
        if m:
            col2rate[col] = parse_rate(m.group("rate"))
    if not col2rate:
        raise ValueError(
            "No *_answer{j} columns found. Ensure columns follow <method>_<rate>_answer<idx> or base_answer<idx>."
        )
    return col2rate

def per_method_key(colname: str) -> str:
    """
    Normalize 'duo_0p5_answer12' -> 'duo_0p5'; 'base_answer7' -> 'base'.
    """
    m = ANSWER_RE.match(colname)
    assert m, f"Unexpected column format: {colname}"
    prefix = m.group("prefix")
    rate = m.group("rate")
    return prefix if rate is None else f"{prefix}_{rate}"

def load_duo_rate_series(duo_rates_df: pd.DataFrame) -> Dict[str, pd.Series]:
    """
    Detect Duo *_ratio_mean columns and map:
      'duo_0p75' -> Series, 'duo_0p5' -> Series, 'duo_0p25' -> Series
    """
    mapping: Dict[str, pd.Series] = {}
    for col in duo_rates_df.columns:
        if col.startswith("duo_") and col.endswith("_ratio_mean"):
            key = col.removesuffix("_ratio_mean")  # e.g., duo_0p75_ratio_mean -> duo_0p75
            mapping[key] = pd.to_numeric(duo_rates_df[col], errors="coerce")
    return mapping

def compute_utilities(
    df: pd.DataFrame,
    alphas=(0.1, 1.0, 10.0),
    duo_rate_overrides: Optional[Dict[str, pd.Series]] = None,
):
    """
    Compute utility for every *_answer{j} column.
    - Duo columns can use per-row overrides from duo_rate_overrides if provided.
    - All other methods (kvzip, keydiff, knorm, snapkv, think, base) use nominal rates from names.
    """
    if "length" not in df.columns:
        raise ValueError("Missing required column: 'length'")

    col2rate = find_answer_columns(df)
    max_size = float(df["length"].max())

    out_by_alpha = {}
    for a in alphas:
        g = df.copy()
        for col, nominal_rate in col2rate.items():
            m = ANSWER_RE.match(col)
            assert m
            prefix = m.group("prefix")
            rate_token = m.group("rate")
            key = prefix if rate_token is None else f"{prefix}_{rate_token}"

            # Determine effective compression rate
            if prefix == "duo" and duo_rate_overrides is not None and key in duo_rate_overrides:
                eff_rate = duo_rate_overrides[key]  # Series aligned to rows
                if len(eff_rate) != len(g):
                    raise ValueError(
                        f"Length mismatch for {key}: override has {len(eff_rate)} rows, input has {len(g)}."
                    )
                size = g["length"] * (1.0 - eff_rate)
            else:
                size = g["length"] * (1.0 - nominal_rate)

            norm_len = size / max_size
            q = pd.to_numeric(g[col], errors="coerce")
            g[col] = a * q - norm_len  # utility

        out_by_alpha[a] = g
    return out_by_alpha

def summarize_means(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average utility per method key (across all question columns of that method).
    """
    col2rate = find_answer_columns(df)
    groups = {}
    for col in col2rate.keys():
        groups.setdefault(per_method_key(col), []).append(col)

    rows = []
    for key, cols in sorted(groups.items()):
        mean_val = pd.to_numeric(df[cols].stack(), errors="coerce").mean()
        rows.append({"method": key, "mean": mean_val})
    return pd.DataFrame(rows).sort_values("method").reset_index(drop=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Input CSV path (quality scores).")
    ap.add_argument("--alphas", nargs="*", type=float, default=[0.1, 1.0, 10.0],
                    help="One or more alpha values. Default: 0.1 1 10")
    ap.add_argument("--outdir", default=None, help="Output directory. Default: alongside input.")
    ap.add_argument("--duo-rates", dest="duo_rates_csv", default=None,
                    help=("Optional CSV with per-row Duo actual rates: "
                          "dataset,index_in_dataset,duo_0p75_ratio_mean,duo_0p5_ratio_mean,duo_0p25_ratio_mean,..."))
    args = ap.parse_args()

    in_csv = args.in_csv
    outdir = args.outdir or os.path.dirname(os.path.abspath(in_csv)) or "."
    os.makedirs(outdir, exist_ok=True)

    df = pd.read_csv(in_csv, low_memory=False)

    # Build Duo overrides if provided
    duo_overrides = None
    if args.duo_rates_csv:
        rates_df = pd.read_csv(args.duo_rates_csv, low_memory=False)
        for k in ("dataset", "index_in_dataset"):
            if k not in df.columns or k not in rates_df.columns:
                raise ValueError(f"Join key '{k}' must exist in both --in and --duo-rates CSVs.")
        # Align to input row order
        merged = pd.merge(
            df[["dataset", "index_in_dataset"]],
            rates_df,
            on=["dataset", "index_in_dataset"],
            how="left",
            validate="one_to_one",
        )
        duo_overrides = load_duo_rate_series(merged)
        if not duo_overrides:
            raise ValueError(
                "No Duo *_ratio_mean columns found in --duo-rates CSV "
                "(e.g., duo_0p75_ratio_mean, duo_0p5_ratio_mean, duo_0p25_ratio_mean)."
            )
        print("[INFO] Using Duo per-row rates from:", ", ".join(sorted([k + "_ratio_mean" for k in duo_overrides])))

    # Compute + write
    outs = compute_utilities(df, alphas=tuple(args.alphas), duo_rate_overrides=duo_overrides)
    for a, g in outs.items():
        base, _ = os.path.splitext(os.path.basename(in_csv))
        out_csv = os.path.join(outdir, f"{base}.alpha{a:g}.utility.csv")
        g.to_csv(out_csv, index=False)
        print(f"[WROTE] {out_csv}")

        means = summarize_means(g)
        print(f"\n[MEANS] alpha={a:g}")
        print(means.to_string(index=False))

if __name__ == "__main__":
    import pandas as pd  # keep local import visible if users paste parts
    main()
