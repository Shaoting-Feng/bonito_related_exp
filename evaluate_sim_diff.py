#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build (similarity, utility_diff) pairs within each context.

Inputs
------
--answers: CSV with per-row context and per-question *answer+utility* pairs,
           where each utility column is IMMEDIATELY AFTER its *_answer{n} column.
--sims:    CSV with pairwise similarities for the SAME (dataset, index_in_dataset),
           columns: dataset, index_in_dataset, num_questions,
                    sim_q1_q2, sim_q1_q3, ..., sim_q42_q43 (upper-triangular, i<j)

Output
------
--out: CSV with columns:
  dataset,index_in_dataset,q_i,q_j,similarity,utility_diff

Definitions
-----------
- For each question i, let utility_i_best = max utility across all methods.
- For each other question j, take j’s best method and apply it to i
  (utility_i_using_other_best_method). Then:
  utility_diff = utility_i_best - utility_i_using_other_best_method  (>= 0)
"""

import argparse
import re
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd

MAX_Q_DEFAULT = 43
ANSWER_RE = re.compile(r"^(.*)_answer(\d+)$")  # captures: method, question number


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="Path to answers+utilities CSV")
    ap.add_argument("--sims", required=True, help="Path to pairwise similarities CSV")
    ap.add_argument("--out", required=True, help="Path to write output CSV")
    ap.add_argument("--max-q", type=int, default=MAX_Q_DEFAULT, help="Max question index to consider (default 43)")
    return ap.parse_args()


def detect_methods_nextcol(df: pd.DataFrame, max_q: int) -> Dict[str, Dict[int, Dict[str, str]]]:
    """
    Detect methods via '*_answer{n}' and assume the *next* column is the utility.
    Returns: method -> { q -> {"answer": ans_col, "utility": util_col_or_None} }
    """
    cols = list(df.columns)
    name_to_pos = {c: i for i, c in enumerate(cols)}
    methods_map: Dict[str, Dict[int, Dict[str, str]]] = {}

    for c in cols:
        m = ANSWER_RE.match(c)
        if not m:
            continue
        method = m.group(1)
        q = int(m.group(2))
        if not (1 <= q <= max_q):
            continue
        ans_pos = name_to_pos[c]
        util_col = cols[ans_pos + 1] if ans_pos + 1 < len(cols) else None
        methods_map.setdefault(method, {})[q] = {"answer": c, "utility": util_col}

    return methods_map


def sim_lookup(sim_row: pd.Series, i: int, j: int) -> Optional[float]:
    """Return similarity(i,j) using upper-triangular 'sim_qA_qB' with A < B."""
    if i == j:
        return None
    a, b = (i, j) if i < j else (j, i)
    col = f"sim_q{a}_q{b}"
    val = sim_row.get(col, np.nan)
    return float(val) if pd.notna(val) else None


def per_row_best_and_table(
    row: pd.Series,
    methods_map: Dict[str, Dict[int, Dict[str, str]]],
) -> Tuple[Dict[int, float], Dict[str, Dict[int, float]]]:
    """
    Build:
      best_util[q] = best utility across methods for question q
      util_table[method][q] = utility for (method,q) if numeric
    """
    best_util: Dict[int, float] = {}
    util_table: Dict[str, Dict[int, float]] = {}

    # gather per-method utilities
    for method, per_q in methods_map.items():
        util_table[method] = {}
        for q, cols in per_q.items():
            ucol = cols["utility"]
            if ucol is None or ucol not in row.index:
                continue
            try:
                u = float(row[ucol])
            except Exception:
                continue
            if np.isfinite(u):
                util_table[method][q] = u

    # best per q
    questions = set()
    for per_q in methods_map.values():
        questions.update(per_q.keys())

    for q in sorted(questions):
        best = -np.inf
        for method, qmap in util_table.items():
            if q in qmap:
                if qmap[q] > best:
                    best = qmap[q]
        if np.isfinite(best):
            best_util[q] = best

    return best_util, util_table


def main():
    args = parse_args()
    df_ans = pd.read_csv(args.answers)
    df_sim = pd.read_csv(args.sims)

    key_cols = ["dataset", "index_in_dataset"]
    if not set(key_cols).issubset(df_ans.columns) or not set(key_cols).issubset(df_sim.columns):
        raise ValueError("Both CSVs must include 'dataset' and 'index_in_dataset'.")

    # Index similarities
    df_sim_idx = df_sim.set_index(key_cols)

    # Detect methods assuming next column is the utility
    methods_map = detect_methods_nextcol(df_ans, args.max_q)
    if not methods_map:
        raise ValueError("No '*_answer{n}' columns found; cannot detect methods.")

    out_rows: List[dict] = []

    for _, row in df_ans.iterrows():
        ds = row["dataset"]
        idx = row["index_in_dataset"]
        num_q = int(row.get("num_questions", args.max_q))
        num_q = max(1, min(num_q, args.max_q))

        key = (ds, idx)
        if key not in df_sim_idx.index:
            continue
        sim_row = df_sim_idx.loc[key]

        best_util, util_table = per_row_best_and_table(row, methods_map)

        # Consider existing questions 1..num_q that have a best utility
        qs = [q for q in range(1, num_q + 1) if q in best_util]
        if len(qs) <= 1:
            continue

        # For each i, apply j's best method to i and compute gap
        # First find best method name per j
        # (We derive it from util_table by argmax per j.)
        best_method_for_q: Dict[int, Optional[str]] = {}
        for q in qs:
            best_m = None
            best_u = -np.inf
            for method, qmap in util_table.items():
                if q in qmap and qmap[q] > best_u:
                    best_u = qmap[q]
                    best_m = method
            best_method_for_q[q] = best_m

        for i in qs:
            u_i_best = best_util[i]
            for j in qs:
                if j == i:
                    continue
                m_j = best_method_for_q[j]
                if m_j is None:
                    continue
                # utility of i if we force j's best method
                u_i_using_j = util_table.get(m_j, {}).get(i, None)
                if u_i_using_j is None:
                    continue
                s_ij = sim_lookup(sim_row, i, j)
                if s_ij is None:
                    continue
                out_rows.append({
                    "dataset": ds,
                    "index_in_dataset": idx,
                    "q_i": i,
                    "q_j": j,
                    "similarity": s_ij,
                    "utility_diff": float(u_i_best) - float(u_i_using_j),
                })

    out_df = pd.DataFrame(out_rows, columns=[
        "dataset", "index_in_dataset", "q_i", "q_j", "similarity", "utility_diff"
    ])
    out_df.to_csv(args.out, index=False)
    print(f"Wrote {len(out_df)} rows to {args.out}")


if __name__ == "__main__":
    main()
