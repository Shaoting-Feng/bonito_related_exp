#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute per-context utility sums from:
  1) First CSV: contains answers/utilities for base, duo_*, kvzip_* per question.
  2) Second CSV: contains upper-triangular pairwise similarities between questions.

For each context (dataset, index_in_dataset):
  - best_sum: sum over questions of the max utility across methods
  - neighbor_method_sum: for each question i, find its most similar j (j!=i),
      take j's best method m*_j, and apply it to i; sum over i
  - random_method_sum: pick one method uniformly at random per question (seedable)
  - random_query_sum: pick a random question j, take its best method m*_j; apply it to every i
  - average_method_sum: find the most common best method across questions; apply it to all questions
  - best_method_per_context_sum: best fixed method (single config) per context by total sum
  - neighbor_or_best0p9_sum: if max similarity for i exceeds 0.9, use that neighbor's best method;
      otherwise use the context's best fixed method; sum over i
  - fixed method sums: e.g., base_sum, duo_0p75_sum, kvzip_0p5_sum, ...

Additionally:
  - *_highsim metrics are computed only over queries whose max neighbor similarity > 0.9
  - The plot is generated using ONLY the high-sim subset (contexts with highsim_count > 0)

Outputs:
  - --out-csv: per-context summary table
  - --plot:    bar chart of average utility across contexts for HIGH-SIM subset
"""

import argparse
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
    x = values.copy()
    mask_nan = np.isnan(x)
    if mask_nan.all():
        return 0
    x[mask_nan] = -np.inf
    return int(np.nanargmax(x))


def best_method_index_per_question(utils: Dict[str, np.ndarray]) -> np.ndarray:
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)  # (n_q, n_methods)
    n_q, _ = U.shape
    return np.array([argmax_ignore_nan(U[j]) for j in range(n_q)], dtype=int)


def compute_neighbor_method_sum(utils: Dict[str, np.ndarray], S: np.ndarray) -> float:
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)
    n_q, _ = U.shape
    best_m_for_j = best_method_index_per_question(utils)
    total = 0.0
    for i in range(n_q):
        sims = S[i].copy()
        sims[i] = -np.inf
        j = int(np.nanargmax(sims))
        v = U[i, best_m_for_j[j]]
        if not np.isnan(v):
            total += float(v)
    return total


def compute_fixed_sums(utils: Dict[str, np.ndarray]) -> Dict[str, float]:
    sums = {}
    for m, arr in utils.items():
        s = float(np.nansum(arr))
        sums[f"{m}_sum"] = s
    return sums


def compute_best_sum(utils: Dict[str, np.ndarray]) -> float:
    U = np.stack([utils[m] for m in utils], axis=1)
    per_q_max = np.nanmax(U, axis=1)
    per_q_max[np.isnan(per_q_max)] = 0.0
    return float(np.sum(per_q_max))


def compute_random_method_sum(utils: Dict[str, np.ndarray], rng: np.random.Generator) -> float:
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
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)
    n_q, _ = U.shape
    best_m_for_j = best_method_index_per_question(utils)
    if n_q == 0:
        return 0.0
    j = int(rng.integers(low=0, high=n_q))
    m_star = best_m_for_j[j]
    col = U[:, m_star]
    return float(np.nansum(col))


def compute_average_method_sum(utils: Dict[str, np.ndarray]) -> float:
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)
    if U.size == 0:
        return 0.0
    best_m_for_j = best_method_index_per_question(utils)
    counts = np.bincount(best_m_for_j, minlength=U.shape[1])
    m_mode = int(np.argmax(counts))
    return float(np.nansum(U[:, m_mode]))


def best_fixed_method_index_and_sum(utils: Dict[str, np.ndarray]) -> Tuple[int, float]:
    """Return (index_of_best_fixed_method, best_sum_value) over ALL queries."""
    methods = list(utils.keys())
    sums = np.array([np.nansum(utils[m]) for m in methods], dtype=float)
    idx = int(np.nanargmax(sums)) if sums.size else 0
    val = float(sums[idx]) if sums.size else 0.0
    return idx, val


def compute_neighbor_or_best_sum(utils: Dict[str, np.ndarray], S: np.ndarray, threshold: float = 0.9) -> float:
    """
    For each question i:
      - Let j = argmax_{j!=i} sim(i,j).
      - If sim(i,j) > threshold: use j's best method for i.
        Else: use the context's best fixed method (single config maximizing total sum).
    Sum utilities across i (NaNs -> 0).
    """
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)  # (n_q, n_methods)
    n_q, _ = U.shape
    best_m_for_j = best_method_index_per_question(utils)
    best_fixed_idx, _ = best_fixed_method_index_and_sum(utils)

    total = 0.0
    for i in range(n_q):
        sims = S[i].copy()
        sims[i] = -np.inf
        j = int(np.nanargmax(sims))
        sim_max = sims[j]
        pick_idx = best_m_for_j[j] if sim_max > threshold else best_fixed_idx
        v = U[i, pick_idx]
        if not np.isnan(v):
            total += float(v)
    return total


# ===== HIGH-SIM (nearest > 0.9) helpers =====

def _max_neighbor_sims(S: np.ndarray) -> np.ndarray:
    """Return per-question max similarity to any other question (exclude diagonal)."""
    sims = S.copy()
    np.fill_diagonal(sims, -np.inf)
    return np.nanmax(sims, axis=1)

def _sum_masked(vec: np.ndarray, mask: np.ndarray | None) -> float:
    if mask is None:
        return float(np.nansum(vec))
    return float(np.nansum(vec[mask]))

def compute_best_sum_masked(utils: Dict[str, np.ndarray], mask: np.ndarray | None) -> float:
    U = np.stack([utils[m] for m in utils], axis=1)
    per_q_max = np.nanmax(U, axis=1)
    per_q_max[np.isnan(per_q_max)] = 0.0
    return _sum_masked(per_q_max, mask)

def compute_fixed_sums_masked(utils: Dict[str, np.ndarray], mask: np.ndarray | None) -> Dict[str, float]:
    out = {}
    for m, arr in utils.items():
        out[f"{m}_sum_highsim"] = _sum_masked(arr, mask)
    return out

def compute_neighbor_method_sum_masked(utils: Dict[str, np.ndarray], S: np.ndarray, mask: np.ndarray | None) -> float:
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)
    n_q, _ = U.shape
    best_m_for_j = best_method_index_per_question(utils)
    total = 0.0
    idxs = range(n_q) if mask is None else np.where(mask)[0]
    for i in idxs:
        sims = S[i].copy()
        sims[i] = -np.inf
        j = int(np.nanargmax(sims))
        v = U[i, best_m_for_j[j]]
        if not np.isnan(v):
            total += float(v)
    return total

def compute_random_method_sum_masked(utils: Dict[str, np.ndarray], rng: np.random.Generator, mask: np.ndarray | None) -> float:
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)
    n_q, n_m = U.shape
    total = 0.0
    idxs = range(n_q) if mask is None else np.where(mask)[0]
    for i in idxs:
        m_idx = int(rng.integers(low=0, high=n_m))
        v = U[i, m_idx]
        if not np.isnan(v):
            total += float(v)
    return total

def compute_random_query_sum_masked(utils: Dict[str, np.ndarray], rng: np.random.Generator, mask: np.ndarray | None) -> float:
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)
    n_q, _ = U.shape
    if n_q == 0:
        return 0.0
    best_m_for_j = best_method_index_per_question(utils)
    j = int(rng.integers(low=0, high=n_q))  # choose provider j from all
    m_star = best_m_for_j[j]
    col = U[:, m_star]
    return _sum_masked(col, mask)

def compute_average_method_sum_masked(utils: Dict[str, np.ndarray], mask: np.ndarray | None) -> float:
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)
    if U.size == 0:
        return 0.0
    best_m_for_j = best_method_index_per_question(utils)
    counts = np.bincount(best_m_for_j, minlength=U.shape[1])
    m_mode = int(np.argmax(counts))
    return _sum_masked(U[:, m_mode], mask)

def best_fixed_method_index_and_sum_masked(utils: Dict[str, np.ndarray], mask: np.ndarray | None) -> Tuple[int, float]:
    methods = list(utils.keys())
    sums = []
    for m in methods:
        sums.append(_sum_masked(utils[m], mask))
    sums = np.array(sums, dtype=float)
    idx = int(np.nanargmax(sums)) if sums.size else 0
    val = float(sums[idx]) if sums.size else 0.0
    return idx, val

def compute_neighbor_or_best_sum_masked(utils: Dict[str, np.ndarray], S: np.ndarray, threshold: float, mask: np.ndarray | None) -> float:
    methods = list(utils.keys())
    U = np.stack([utils[m] for m in methods], axis=1)
    n_q, _ = U.shape
    best_m_for_j = best_method_index_per_question(utils)
    # keep definition: best-fixed model is chosen on ALL queries (not masked),
    # while summation applies mask. If you'd rather re-choose on the subset,
    # replace with best_fixed_method_index_and_sum_masked(utils, mask) below.
    best_fixed_idx, _ = best_fixed_method_index_and_sum(utils)

    total = 0.0
    idxs = range(n_q) if mask is None else np.where(mask)[0]
    for i in idxs:
        sims = S[i].copy()
        sims[i] = -np.inf
        j = int(np.nanargmax(sims))
        sim_max = sims[j]
        pick_idx = best_m_for_j[j] if sim_max > threshold else best_fixed_idx
        v = U[i, pick_idx]
        if not np.isnan(v):
            total += float(v)
    return total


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
    # Iterate rows in answers CSV; skip those not in sims_map
    for _, row in df_ans.iterrows():
        key = tuple(row[c] for c in key_cols)
        if key not in sims_map.index:
            continue  # Skip rows without similarity info

        # Number of questions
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

        # ---- HIGH-SIM mask: nearest neighbor similarity > 0.9 ----
        max_nei = _max_neighbor_sims(S)          # shape: (n_q,)
        mask_high = max_nei > 0.9
        high_count = int(np.sum(mask_high))

        # ---- Compute sums on ALL queries ----
        fixed_sums = compute_fixed_sums(utils)
        best_sum = compute_best_sum(utils)
        neighbor_sum = compute_neighbor_method_sum(utils, S)
        random_method_sum = compute_random_method_sum(utils, rng)
        random_query_sum = compute_random_query_sum(utils, rng)
        average_method_sum = compute_average_method_sum(utils)
        best_fixed_idx, best_fixed_val = best_fixed_method_index_and_sum(utils)
        best_method_per_context_sum = float(best_fixed_val)
        neighbor_or_best0p9_sum = compute_neighbor_or_best_sum(utils, S, threshold=0.9)

        # ---- Compute sums ONLY on HIGH-SIM queries ----
        fixed_sums_high = compute_fixed_sums_masked(utils, mask_high)
        best_sum_high = compute_best_sum_masked(utils, mask_high)
        neighbor_sum_high = compute_neighbor_method_sum_masked(utils, S, mask_high)
        random_method_sum_high = compute_random_method_sum_masked(utils, rng, mask_high)
        random_query_sum_high = compute_random_query_sum_masked(utils, rng, mask_high)
        average_method_sum_high = compute_average_method_sum_masked(utils, mask_high)

        # Keep "best fixed" selection on ALL queries, but sum only on high-sim queries:
        _, best_fixed_val_high = best_fixed_method_index_and_sum_masked(utils, mask_high)
        best_method_per_context_sum_high = float(best_fixed_val_high)

        neighbor_or_best0p9_sum_high = compute_neighbor_or_best_sum_masked(utils, S, threshold=0.9, mask=mask_high)

        out = {
            "dataset": row["dataset"],
            "index_in_dataset": row["index_in_dataset"],
            "num_questions": n_q,

            # full-set metrics
            "best_sum": best_sum,
            "neighbor_method_sum": neighbor_sum,
            "random_method_sum": random_method_sum,
            "random_query_sum": random_query_sum,
            "average_method_sum": average_method_sum,
            "best_method_per_context_sum": best_method_per_context_sum,
            "neighbor_or_best0p9_sum": neighbor_or_best0p9_sum,

            # high-sim-only metrics
            "highsim_count": high_count,
            "best_sum_highsim": best_sum_high,
            "neighbor_method_sum_highsim": neighbor_sum_high,
            "random_method_sum_highsim": random_method_sum_high,
            "random_query_sum_highsim": random_query_sum_high,
            "average_method_sum_highsim": average_method_sum_high,
            "best_method_per_context_sum_highsim": best_method_per_context_sum_high,
            "neighbor_or_best0p9_sum_highsim": neighbor_or_best0p9_sum_high,
        }
        out.update(fixed_sums)
        out.update(fixed_sums_high)  # *_sum_highsim for each fixed method

        rows.append(out)

    if not rows:
        raise ValueError("No overlapping contexts between the two CSVs (or zero questions).")

    df_out = pd.DataFrame(rows)

    # Save results CSV
    df_out.to_csv(args.out_csv, index=False)

    # ---- Plot: mean utility across contexts for HIGH-SIM ONLY ----
    df_plot = df_out[df_out["highsim_count"] > 0].copy()
    if df_plot.empty:
        raise ValueError("No queries with nearest-neighbor similarity > 0.9; cannot plot high-sim subset.")

    # Select only *_highsim strategy columns
    strategy_cols = [
        "best_sum_highsim",
        "neighbor_method_sum_highsim",
        "random_method_sum_highsim",
        "random_query_sum_highsim",
        "average_method_sum_highsim",
        "best_method_per_context_sum_highsim",
        "neighbor_or_best0p9_sum_highsim",
    ]
    # Include fixed-method *_sum_highsim columns
    strategy_cols += [c for c in df_plot.columns if c.endswith("_sum_highsim") and c not in strategy_cols]

    means = df_plot[strategy_cols].mean(numeric_only=True)

    plt.figure(figsize=(max(8, 0.5 * len(means)), 5))
    plt.bar(range(len(means)), means.values)
    plt.xticks(range(len(means)), means.index, rotation=45, ha="right")
    plt.ylabel("Average utility sum (high-sim queries only)")
    plt.title("High-sim (nearest > 0.9) — Utility comparison across strategies")
    plt.tight_layout()
    plt.savefig(args.plot, dpi=200)
    plt.close()

    print(f"Wrote per-context summary to: {args.out_csv}")
    print(f"Wrote HIGH-SIM comparison plot to: {args.plot}")
    print("\nTop strategies on HIGH-SIM queries by average utility:")
    print(means.sort_values(ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
