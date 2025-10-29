#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute per-context utility sums from:
  1) First CSV: contains answers/utilities for base, duo_*, kvzip_* per question.
  2) Second CSV: contains upper-triangular pairwise similarities between questions.

For each context (dataset, index_in_dataset):
  - best_sum: sum over questions of the max utility across all methods
  - neighbor_method_sum: for each question i, find its most similar j (j!=i),
      take j's best method m*_j, and apply that method to i; sum over i
  - fixed method sums: e.g., base_sum, duo_0p75_sum, kvzip_0p5_sum, ...
  - random_sum: pick one method uniformly at random per question (seedable)
  - expected_random_sum: sum over questions of the mean utility across methods (reference)

Outputs:
  - --out-csv: per-context summary table
  - --plot:    bar chart of average utility across contexts for all strategies

Assumptions:
  - "answer" columns are numeric utilities (higher is better).
  - First CSV may have up to question1..question43; honor per-row num_questions.
  - Similarity CSV columns are named like 'sim_q1_q2' (upper triangular, i<j).

Usage:
  python3 utility_sums.py --first first.csv --sims sims.csv --out-csv summary.csv --plot summary.png --seed 42
"""

import argparse
import itertools
import math
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ANSWER_COL_RE = re.compile(r"^(?P<method>.+)_answer(?P<q>\d+)$")
SIM_COL_RE   = re.compile(r"^sim_q(?P<i>\d+)_q(?P<j>\d+)$")

def parse_args():
    p = argparse.ArgumentParser(description="Per-context utility sums from answers and similarities.")
    p.add_argument("--first", required=True, help="First CSV (answers/utilities)")
    p.add_argument("--sims", required=True, help="Second CSV (pairwise similarities, upper triangular)")
    p.add_argument("--out-csv", required=True, help="Output CSV path for per-context summaries")
    p.add_argument("--plot", required=True, help="Output image path for the summary bar chart")
    p.add_argument("--seed", type=int, default=123, help="Random seed for random method selection")
    p.add_argument("--strict", action="store_true",
                   help="If set, raise on missing columns instead of treating as NaN.")
    return p.parse_args()


def discover_methods(answer_cols: List[str]) -> List[str]:
    """
    From columns like 'base_answer1', 'duo_0p75_answer3', return unique method names:
      ['base', 'duo_0p75', 'duo_0p5', 'duo_0p25', 'kvzip_0p7', 'kvzip_0p5', 'kvzip_0p3', ...]
    """
    methods = []
    seen = set()
    for c in answer_cols:
        m = ANSWER_COL_RE.match(c)
        if m:
            method = m.group("method")
            if method not in seen:
                seen.add(method)
                methods.append(method)
    # Keep a stable, readable order: base first, then others sorted
    base_first = [m for m in methods if m == "base"]
    others = sorted([m for m in methods if m != "base"])
    return base_first + others


def build_sim_lookup(sim_row: pd.Series, n_q: int) -> np.ndarray:
    """
    Build an (n_q x n_q) symmetric similarity matrix from upper-triangular columns sim_qi_qj (i<j).
    Diagonal set to 1.0. Missing entries become -inf to ensure they are never chosen as maxima.
    """
    S = np.full((n_q, n_q), -np.inf, dtype=float)
    np.fill_diagonal(S, 1.0)
    for col, val in sim_row.items():
        m = SIM_COL_RE.match(col)
        if not m:
            continue
        i = int(m.group("i"))
        j = int(m.group("j"))
        if i < 1 or j < 1 or i > n_q or j > n_q or i >= j:
            continue
        try:
            v = float(val)
        except Exception:
            v = float("nan")
        if not math.isnan(v):
            S[i-1, j-1] = v
            S[j-1, i-1] = v
    return S


def per_row_utilities(row: pd.Series, methods: List[str], n_q: int, strict: bool) -> Dict[str, np.ndarray]:
    """
    For a row in the first CSV, return a dict method -> utilities vector (length n_q).
    Missing cells become np.nan (or raise if strict).
    """
    utils: Dict[str, np.ndarray] = {}
    for method in methods:
        arr = np.full(n_q, np.nan, dtype=float)
        for q in range(1, n_q+1):
            col = f"{method}_answer{q}"
            if col in row:
                try:
                    arr[q-1] = float(row[col])
                except Exception:
                    # non-numeric -> NaN
                    arr[q-1] = np.nan
            else:
                if strict:
                    raise KeyError(f"Missing column: {col}")
                # else leave NaN
        utils[method] = arr
    return utils


def argmax_ignore_nan(values: np.ndarray) -> int:
    """Return index of max treating NaNs as -inf; if all NaN, returns 0."""
    x = values.copy()
    mask_nan = np.isnan(x)
    if mask_nan.all():
        return 0
    x[mask_nan] = -np.inf
    return int(np.nanargmax(x))


def compute_neighbor_method_sum(utils: Dict[str, np.ndarray], S: np.ndarray) -> float:
    """
    For each question i, find most similar j!=i; choose j's best method and apply it to i.
    Sum utilities over i (NaNs contribute 0).
    """
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)  # shape: (n_q, n_methods)
    n_q, n_m = U.shape
    # Best method per question j
    best_m_for_j = np.array([argmax_ignore_nan(U[j]) for j in range(n_q)], dtype=int)
    total = 0.0
    for i in range(n_q):
        # exclude i itself
        sims = S[i].copy()
        sims[i] = -np.inf
        j = int(np.nanargmax(sims))  # if all -inf (degenerate), returns 0
        m_star = best_m_for_j[j]
        v = U[i, m_star]
        if not np.isnan(v):
            total += float(v)
    return total


def compute_fixed_sums(utils: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Sum utilities across questions for each fixed method (NaNs -> 0)."""
    sums = {}
    for m, arr in utils.items():
        s = float(np.nansum(arr))
        sums[f"{m}_sum"] = s
    return sums


def compute_best_sum(utils: Dict[str, np.ndarray]) -> float:
    """Sum over questions of the max utility across methods (NaNs ignored)."""
    U = np.stack([utils[m] for m in utils], axis=1)  # (n_q, n_methods)
    per_q_max = np.nanmax(U, axis=1)
    per_q_max[np.isnan(per_q_max)] = 0.0
    return float(np.sum(per_q_max))


def compute_random_sum(utils: Dict[str, np.ndarray], rng: np.random.Generator) -> float:
    """
    Uniform random method per question among methods that have at least one non-NaN value.
    If a method's utility for that question is NaN, it contributes NaN and is treated as 0.
    """
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)  # (n_q, n_methods)
    n_q, n_m = U.shape
    total = 0.0
    for i in range(n_q):
        # Sample a method uniformly at random among all methods
        m_idx = int(rng.integers(low=0, high=n_m))
        v = U[i, m_idx]
        if not np.isnan(v):
            total += float(v)
    return total


def compute_expected_random_sum(utils: Dict[str, np.ndarray]) -> float:
    """Sum over questions of the mean utility across methods (ignoring NaNs per question)."""
    U = np.stack([utils[m] for m in utils], axis=1)  # (n_q, n_methods)
    means = np.nanmean(U, axis=1)
    means[np.isnan(means)] = 0.0
    return float(np.sum(means))


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # Load CSVs
    df_ans = pd.read_csv(args.first)
    df_sims = pd.read_csv(args.sims)

    # Sanity key join
    key_cols = ["dataset", "index_in_dataset"]
    if not set(key_cols).issubset(df_ans.columns) or not set(key_cols).issubset(df_sims.columns):
        raise ValueError("Both CSVs must include 'dataset' and 'index_in_dataset' columns.")
    # Use inner join to keep only contexts present in both
    # Keep 'num_questions' from answers if present, else from sims
    keep_cols = [c for c in df_ans.columns if ANSWER_COL_RE.match(c)]
    methods = discover_methods(keep_cols)
    if not methods:
        raise ValueError("No *_answer{q} columns found in the first CSV.")

    # Build an index for sims rows for quick lookup
    sims_map = df_sims.set_index(key_cols)

    rows = []
    # Iterate rows in answers CSV; skip those not in sims_map
    for idx, row in df_ans.iterrows():
        key = tuple(row[c] for c in key_cols)
        if key not in sims_map.index:
            # Skip rows without similarity info
            continue
        # Number of questions: prefer row['num_questions'] if present, else from sims
        if "num_questions" in df_ans.columns and not pd.isna(row["num_questions"]):
            n_q = int(row["num_questions"])
        else:
            n_q_val = sims_map.loc[key, "num_questions"]
            n_q = int(n_q_val) if not pd.isna(n_q_val) else 0
        n_q = max(0, min(n_q, 43))
        if n_q == 0:
            continue

        # Utilities for this row
        utils = per_row_utilities(row, methods, n_q, strict=args.strict)

        # Similarity matrix for this row
        sim_row = sims_map.loc[key]
        S = build_sim_lookup(sim_row, n_q)

        # Compute sums
        fixed_sums = compute_fixed_sums(utils)
        best_sum = compute_best_sum(utils)
        neighbor_sum = compute_neighbor_method_sum(utils, S)
        random_sum = compute_random_sum(utils, rng)
        expected_random_sum = compute_expected_random_sum(utils)

        out = {
            "dataset": row["dataset"],
            "index_in_dataset": row["index_in_dataset"],
            "num_questions": n_q,
            "best_sum": best_sum,
            "neighbor_method_sum": neighbor_sum,
            "random_sum": random_sum,
            "expected_random_sum": expected_random_sum,
        }
        out.update(fixed_sums)
        rows.append(out)

    if not rows:
        raise ValueError("No overlapping contexts between the two CSVs (or zero questions).")

    df_out = pd.DataFrame(rows)

    # Save results CSV
    df_out.to_csv(args.out_csv, index=False)

    # ---- Plot: mean utility across contexts for all strategies ----
    # Gather columns to plot
    strategy_cols = ["best_sum", "neighbor_method_sum", "random_sum", "expected_random_sum"]
    # Add all fixed method sum columns
    strategy_cols += [c for c in df_out.columns if c.endswith("_sum") and c not in strategy_cols]

    # Compute means
    means = df_out[strategy_cols].mean(numeric_only=True)
    # Plot bar chart (single figure, one chart)
    plt.figure(figsize=(max(8, 0.5 * len(means)), 5))
    plt.bar(range(len(means)), means.values)
    plt.xticks(range(len(means)), means.index, rotation=45, ha="right")
    plt.ylabel("Average utility sum (across contexts)")
    plt.title("Utility comparison: best / neighbor / random / fixed methods")
    plt.tight_layout()
    plt.savefig(args.plot, dpi=200)
    plt.close()

    # Print a short summary to stdout
    print(f"Wrote per-context summary to: {args.out_csv}")
    print(f"Wrote comparison plot to:     {args.plot}")
    print("\nTop strategies by average utility:")
    print(means.sort_values(ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
