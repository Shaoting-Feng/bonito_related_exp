#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Combine three press CSVs into one.

- Join keys: dataset, index_in_dataset
- Keep metadata once: dataset, index_in_dataset, length, num_questions
- Preserve base_answer* only from the BASE CSV
  * BASE selection rules:
      (1) Prefer the CSV containing any kvzip0* column (EXACT 'kvzip0' or 'kvzip0_'/'kvzip0-')
      (2) Else pick the CSV with the most non-empty base_answer* cells
      (3) Else default to CSV1 with a warning
- Drop ALL non-answer kvzip0* columns globally (e.g., kvzip0_0p0, kvzip0_ratio_mean, etc.)
- Keep all other press columns (e.g., kvzip_0p3, kvzip_0p5, kvzip_0p7, duo_*, simlayerkv_*, ...)
- Robust to BOM/whitespace/case differences in headers
"""

import argparse
import pandas as pd
import sys
import re
from typing import List, Tuple

CANON_KEYS = ["dataset", "index_in_dataset", "length", "num_questions"]

def canon_name(s: str) -> str:
    # Used only for mapping near-miss key names, not for kvzip0 detection.
    return (
        s.replace("\ufeff", "")
         .strip()
         .lower()
         .replace(" ", "")
         .replace("-", "")
         .replace("__", "_")
         .replace("_", "")
    )

def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    fixed = {}
    for c in df.columns:
        new = c.replace("\ufeff", "").strip()
        if new in fixed:
            i = 2
            tmp = f"{new}__{i}"
            while tmp in fixed:
                i += 1
                tmp = f"{new}__{i}"
            new = tmp
        fixed[c] = new
    return df.rename(columns=fixed)

def ensure_key_columns(df: pd.DataFrame) -> pd.DataFrame:
    colmap = {}
    cols_canon = {canon_name(c): c for c in df.columns}
    variants = {
        "dataset": ["dataset"],
        "index_in_dataset": ["index_in_dataset", "indexindataset", "index", "idx", "id"],
        "length": ["length", "len"],
        "num_questions": ["num_questions", "numquestions", "nquestions", "nq"],
    }
    for key, cands in variants.items():
        found = None
        for cand in cands:
            if canon_name(cand) in cols_canon:
                found = cols_canon[canon_name(cand)]
                break
        if found is None and key in df.columns:
            found = key
        if found is None:
            raise KeyError(f"Required column '{key}' not found in CSV (headers sample: {list(df.columns)[:10]})")
        if found != key:
            colmap[found] = key
    if colmap:
        df = df.rename(columns=colmap)
    return df

def coerce_key_types(df: pd.DataFrame) -> pd.DataFrame:
    df["dataset"] = df["dataset"].astype(str)
    df["index_in_dataset"] = df["index_in_dataset"].astype(str)
    return df

def dedup_by_keys(df: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    if df.duplicated(subset=keys).any():
        df = df.drop_duplicates(subset=keys, keep="first")
    return df

# --------- Safe kvzip0 detection/drop (do NOT over-canonicalize) ---------

_KVZIP0_PREFIX_RE = re.compile(r"^kvzip0($|[_-])")  # matches 'kvzip0', 'kvzip0_', 'kvzip0-'

def _norm_for_prefix(s: str) -> str:
    """Lowercase + strip BOM + strip surrounding spaces, but KEEP underscores/dashes."""
    return s.replace("\ufeff", "").strip().lower()

def is_kvzip0_metric_col(col: str) -> bool:
    """
    True for non-answer kvzip0* metric columns we want to drop:
    - 'kvzip0'
    - 'kvzip0_*' or 'kvzip0-*'
    (but NOT base answers, which are 'base_answer*')
    """
    n = _norm_for_prefix(col)
    return bool(_KVZIP0_PREFIX_RE.match(n))

def contains_kvzip0(df: pd.DataFrame) -> bool:
    """Detect presence of any kvzip0* column (safe)."""
    for c in df.columns:
        if is_kvzip0_metric_col(c):
            return True
    return False

def drop_kvzip0_nonanswers(df: pd.DataFrame) -> pd.DataFrame:
    """Drop all kvzip0* columns EXCEPT base_answer* (answers live under 'base_answer*')."""
    to_drop = []
    for c in df.columns:
        if is_kvzip0_metric_col(c) and not c.startswith("base_answer"):
            to_drop.append(c)
    if to_drop:
        df = df.drop(columns=to_drop, errors="ignore")
    return df

# ------------------------------------------------------------------------

def count_nonempty_base_answers(df: pd.DataFrame) -> int:
    base_cols = [c for c in df.columns if c.startswith("base_answer")]
    if not base_cols:
        return 0
    subset = df[base_cols].replace("", pd.NA)
    return int(subset.notna().sum().sum())

def choose_base_index(dfs: List[pd.DataFrame]) -> Tuple[int, str]:
    # (1) CSV containing kvzip0* columns
    for i, df in enumerate(dfs):
        if contains_kvzip0(df):
            return i, f"Using CSV{i+1} as BASE (kvzip0* detected)"
    # (2) Most non-empty base_answer* cells
    counts = [count_nonempty_base_answers(df) for df in dfs]
    if any(c > 0 for c in counts):
        base_idx = max(range(len(dfs)), key=lambda i: counts[i])
        return base_idx, f"Using CSV{base_idx+1} as BASE (most non-empty base_answer*: {counts[base_idx]})"
    # (3) Default
    return 0, "No kvzip0* or base_answer* content found; defaulting to CSV1 as BASE"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv1", required=True)
    ap.add_argument("--csv2", required=True)
    ap.add_argument("--csv3", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Read + normalize
    dfs = []
    for path in [args.csv1, args.csv2, args.csv3]:
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"❌ Failed to read {path}: {e}", file=sys.stderr)
            raise
        df = normalize_headers(df)
        df = ensure_key_columns(df)
        df = coerce_key_types(df)
        df = dedup_by_keys(df, ["dataset", "index_in_dataset"])
        # Drop kvzip0* non-answer columns early for EVERY CSV
        df = drop_kvzip0_nonanswers(df)
        dfs.append(df)

    base_idx, reason = choose_base_index(dfs)
    print(f"✅ {reason}")

    base_df = dfs[base_idx].copy()
    meta_keep = ["dataset", "index_in_dataset"]
    meta_drop_nonbase = [c for c in ["length", "num_questions"] if c in base_df.columns]
    base_answer_cols = [c for c in base_df.columns if c.startswith("base_answer")]

    # Ensure base has no stray kvzip0* metrics
    base_df = drop_kvzip0_nonanswers(base_df)

    merged = base_df.copy()

    for j, df in enumerate(dfs):
        if j == base_idx:
            continue
        # From non-base: drop duplicate metadata & any base_answer* (only base keeps answers).
        drop_cols = []
        drop_cols += [c for c in meta_drop_nonbase if c in df.columns]
        drop_cols += [c for c in df.columns if c.startswith("base_answer")]
        df = df.drop(columns=drop_cols, errors="ignore")
        # Safety: no kvzip0* metrics
        df = drop_kvzip0_nonanswers(df)

        missing_keys = [k for k in meta_keep if k not in df.columns]
        if missing_keys:
            print(f"⚠️ Before merge, CSV{j+1} missing keys {missing_keys}. Head: {list(df.columns)[:12]}", file=sys.stderr)
            df = ensure_key_columns(df)
            if any(k not in df.columns for k in meta_keep):
                raise KeyError(f"Non-base CSV{j+1} lacks join keys after normalization: {missing_keys}")

        try:
            merged = pd.merge(
                merged, df,
                on=meta_keep,
                how="outer",
                validate="one_to_one"
            )
        except Exception as e:
            print(f"⚠️ Merge issue with CSV{j+1}: {e}", file=sys.stderr)
            merged = dedup_by_keys(merged, meta_keep)
            df = dedup_by_keys(df, meta_keep)
            merged = pd.merge(merged, df, on=meta_keep, how="outer")

    # Column order: keys -> meta -> base answers -> others
    meta_present = [c for c in meta_keep if c in merged.columns]
    extra_meta_present = [c for c in ["length", "num_questions"] if c in merged.columns]
    base_answers_present = [c for c in base_answer_cols if c in merged.columns]
    other_cols = [c for c in merged.columns if c not in set(meta_present + extra_meta_present + base_answers_present)]
    final_cols = meta_present + extra_meta_present + base_answers_present + sorted(other_cols)
    merged = merged.reindex(columns=final_cols)

    print(f"✅ Final shape: {merged.shape}")
    merged.to_csv(args.out, index=False)
    print(f"💾 Saved to {args.out}")

if __name__ == "__main__":
    main()
