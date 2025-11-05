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
  - random_method_sum: pick one method uniformly at random per question (seedable)
  - random_query_sum: pick a random question j, take its best method m*_j; apply m*_j to every i
  - average_method_sum: find the most common best method across questions; apply it to all questions
  - fixed method sums: e.g., base_sum, duo_0p75_sum, kvzip_0p5_sum, ...

Outputs:
  - --out-csv: per-context summary table
  - --pdf:     multipage PDF, one page per context with a bar chart of that row's strategies

Assumptions:
  - "answer" columns are numeric utilities (higher is better).
  - First CSV may have up to question1..question43; honor per-row num_questions.
  - Similarity CSV columns are named like 'sim_q1_q2' (upper triangular, i<j).

Usage:
  python3 utility_sums_per_row_pdf.py \
      --first first.csv --sims sims.csv \
      --out-csv summary.csv --pdf summary.pdf --seed 42
"""

import argparse
import math
import re
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ANSWER_COL_RE = re.compile(r"^(?P<method>.+)_answer(?P<q>\d+)$")
SIM_COL_RE   = re.compile(r"^sim_q(?P<i>\d+)_q(?P<j>\d+)$")


def parse_args():
    p = argparse.ArgumentParser(description="Per-context utility sums from answers and similarities (PDF per-row plots).")
    p.add_argument("--first", required=True, help="First CSV (answers/utilities)")
    p.add_argument("--sims", required=True, help="Second CSV (pairwise similarities, upper triangular)")
    p.add_argument("--out-csv", required=True, help="Output CSV path for per-context summaries")
    p.add_argument("--pdf", required=True, help="Output multi-page PDF path (one chart per context)")
    p.add_argument("--seed", type=int, default=123, help="Random seed for random method selection")
    p.add_argument("--strict", action="store_true",
                   help="If set, raise on missing columns instead of treating as NaN.")
    return p.parse_args()


def discover_methods(answer_cols: List[str]) -> List[str]:
    """From columns like 'base_answer1', 'duo_0p75_answer3', return unique method names."""
    methods = []
    seen = set()
    for c in answer_cols:
        m = ANSWER_COL_RE.match(c)
        if m:
            method = m.group("method")
            if method not in seen:
                seen.add(method)
                methods.append(method)
    base_first = [m for m in methods if m == "base"]
    others = sorted([m for m in methods if m != "base"])
    return base_first + others


def build_sim_lookup(sim_row: pd.Series, n_q: int) -> np.ndarray:
    """Build an (n_q x n_q) symmetric similarity matrix from upper-triangular cols sim_qi_qj (i<j)."""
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
            S[i - 1, j - 1] = v
            S[j - 1, i - 1] = v
    return S


def per_row_utilities(row: pd.Series, methods: List[str], n_q: int, strict: bool) -> Dict[str, np.ndarray]:
    """For a row in the first CSV, return a dict method -> utilities vector (length n_q)."""
    utils: Dict[str, np.ndarray] = {}
    for method in methods:
        arr = np.full(n_q, np.nan, dtype=float)
        for q in range(1, n_q + 1):
            col = f"{method}_answer{q}"
            if col in row:
                try:
                    arr[q - 1] = float(row[col])
                except Exception:
                    arr[q - 1] = np.nan
            else:
                if strict:
                    raise KeyError(f"Missing column: {col}")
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


def best_method_index_per_question(utils: Dict[str, np.ndarray]) -> np.ndarray:
    """Return an array best_m_for_j with the argmax method index per question j."""
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)  # (n_q, n_methods)
    n_q, _ = U.shape
    return np.array([argmax_ignore_nan(U[j]) for j in range(n_q)], dtype=int)


def compute_neighbor_method_sum(utils: Dict[str, np.ndarray], S: np.ndarray) -> float:
    """For each i, use most similar j!=i's best method; sum over i (NaNs -> 0)."""
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)  # (n_q, n_methods)
    n_q, _ = U.shape
    best_m_for_j = best_method_index_per_question(utils)
    total = 0.0
    for i in range(n_q):
        sims = S[i].copy()
        sims[i] = -np.inf
        j = int(np.nanargmax(sims))  # if all -inf, returns 0
        m_star = best_m_for_j[j]
        v = U[i, m_star]
        if not np.isnan(v):
            total += float(v)
    return total


def compute_fixed_sums(utils: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Sum utilities across questions for each fixed method (NaNs -> 0)."""
    return {f"{m}_sum": float(np.nansum(arr)) for m, arr in utils.items()}


def compute_best_sum(utils: Dict[str, np.ndarray]) -> float:
    """Sum over questions of the max utility across methods (NaNs ignored)."""
    U = np.stack([utils[m] for m in utils], axis=1)  # (n_q, n_methods)
    per_q_max = np.nanmax(U, axis=1)
    per_q_max[np.isnan(per_q_max)] = 0.0
    return float(np.sum(per_q_max))


def compute_random_method_sum(utils: Dict[str, np.ndarray], rng: np.random.Generator) -> float:
    """Uniform random method per question among all methods (NaNs -> 0)."""
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)
    n_q, n_m = U.shape
    total = 0.0
    for i in range(n_q):
        m_idx = int(rng.integers(low=0, high=n_m))
        v = U[i, m_idx]
        if not np.isnan(v):
            total += float(v)
    return total


def compute_random_query_sum(utils: Dict[str, np.ndarray], rng: np.random.Generator) -> float:
    """Pick random j, take its best m*_j, apply to all i and sum (NaNs -> 0)."""
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)
    n_q, _ = U.shape
    if n_q == 0:
        return 0.0
    best_m_for_j = best_method_index_per_question(utils)
    j = int(rng.integers(low=0, high=n_q))
    m_star = best_m_for_j[j]
    return float(np.nansum(U[:, m_star]))


def compute_average_method_sum(utils: Dict[str, np.ndarray]) -> float:
    """Mode of per-question best methods; apply that single method to all questions and sum."""
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)  # (n_q, n_methods)
    if U.size == 0:
        return 0.0
    best_m_for_j = best_method_index_per_question(utils)
    counts = np.bincount(best_m_for_j, minlength=U.shape[1])
    m_mode = int(np.argmax(counts))  # tie -> lowest index
    return float(np.nansum(U[:, m_mode]))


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

    # Discover methods present in the answers CSV
    keep_cols = [c for c in df_ans.columns if ANSWER_COL_RE.match(c)]
    methods = discover_methods(keep_cols)
    if not methods:
        raise ValueError("No *_answer{q} columns found in the first CSV.")

    # Build an index for sims rows for quick lookup
    sims_map = df_sims.set_index(key_cols)

    rows = []
    plotted_rows = 0

    # Prepare PDF for per-context charts
    with PdfPages(args.pdf) as pdf:
        # Iterate rows in answers CSV; skip those not in sims_map
        for _, row in df_ans.iterrows():
            key = tuple(row[c] for c in key_cols)
            if key not in sims_map.index:
                continue  # Skip rows without similarity info

            # Determine number of questions
            if "num_questions" in df_ans.columns and not pd.isna(row.get("num_questions", np.nan)):
                n_q = int(row["num_questions"])
            else:
                n_q_val = sims_map.loc[key].get("num_questions", np.nan)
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
            random_method_sum = compute_random_method_sum(utils, rng)
            random_query_sum = compute_random_query_sum(utils, rng)
            average_method_sum = compute_average_method_sum(utils)

            out = {
                "dataset": row["dataset"],
                "index_in_dataset": row["index_in_dataset"],
                "num_questions": n_q,
                "best_sum": best_sum,
                "neighbor_method_sum": neighbor_sum,
                "random_method_sum": random_method_sum,
                "random_query_sum": random_query_sum,
                "average_method_sum": average_method_sum,
            }
            out.update(fixed_sums)
            rows.append(out)

            # ---- Per-row plot ----
            # Collect strategies for THIS row
            strategy_items = [
                ("best_sum", best_sum),
                ("neighbor_method_sum", neighbor_sum),
                ("random_method_sum", random_method_sum),
                ("random_query_sum", random_query_sum),
                ("average_method_sum", average_method_sum),
            ]
            # Fixed methods (sorted by name for stable order)
            for k in sorted(fixed_sums.keys()):
                strategy_items.append((k, fixed_sums[k]))

            labels = [k for k, _ in strategy_items]
            values = [v for _, v in strategy_items]

            # Create bar chart
            plt.figure(figsize=(max(9, 0.38 * len(labels)), 5.2))
            x = np.arange(len(labels))
            plt.bar(x, values)
            plt.xticks(x, labels, rotation=50, ha="right")
            plt.ylabel("Utility sum (this context)")
            ds = str(row["dataset"])
            idx = str(row["index_in_dataset"])
            plt.title(f"Context: {ds} / index {idx} (num_questions={n_q})")
            plt.tight_layout()
            pdf.savefig()
            plt.close()
            plotted_rows += 1

    if not rows:
        raise ValueError("No overlapping contexts between the two CSVs (or zero questions). Nothing to write/plot.")

    # Save results CSV
    df_out = pd.DataFrame(rows)
    df_out.to_csv(args.out_csv, index=False)

    # Summary to stdout
    print(f"Wrote per-context summary CSV: {args.out_csv}")
    print(f"Wrote per-context plots PDF:   {args.pdf}")
    print(f"Total contexts plotted:        {plotted_rows}")


if __name__ == "__main__":
    main()
