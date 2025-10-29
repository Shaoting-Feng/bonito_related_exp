#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Find the best method for each (dataset, index_in_dataset, question).

Input
-----
--answers: CSV whose columns contain repeated pairs:
           <method>_answer{q}, <method>_utility{q}   (utility is the NEXT column)
           and base metadata including: dataset, index_in_dataset, num_questions (optional)

Output
------
CSV with: dataset,index_in_dataset,q,best_method,best_utility
"""

import argparse
import re
import pandas as pd
import numpy as np

ANSWER_RE = re.compile(r"^(.*)_answer(\d+)$")

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="Path to answers+utilities CSV")
    ap.add_argument("--out", required=True, help="Path to write output CSV")
    ap.add_argument("--max-q", type=int, default=43, help="Max question index to consider (default 43)")
    return ap.parse_args()

def detect_methods_nextcol(cols, max_q):
    """
    Return: dict[method] -> dict[q] -> {"answer": colname, "utility": next_colname_or_None}
    """
    name_to_pos = {c: i for i, c in enumerate(cols)}
    methods = {}
    for c in cols:
        m = ANSWER_RE.match(c)
        if not m:
            continue
        method, q = m.group(1), int(m.group(2))
        if not (1 <= q <= max_q): 
            continue
        pos = name_to_pos[c]
        util_col = cols[pos + 1] if pos + 1 < len(cols) else None
        methods.setdefault(method, {})[q] = {"answer": c, "utility": util_col}
    return methods

def main():
    args = parse_args()
    df = pd.read_csv(args.answers)

    key_cols = ["dataset", "index_in_dataset"]
    for col in key_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    methods_map = detect_methods_nextcol(list(df.columns), args.max_q)
    if not methods_map:
        raise ValueError("No '*_answer{q}' columns found; cannot detect methods/utilities.")

    out_rows = []
    for _, row in df.iterrows():
        ds = row["dataset"]
        idx = row["index_in_dataset"]
        qmax = int(row.get("num_questions", args.max_q))
        qmax = max(1, min(qmax, args.max_q))

        # best per question
        for q in range(1, qmax + 1):
            best_m = None
            best_u = -np.inf
            for method, per_q in methods_map.items():
                meta = per_q.get(q)
                if not meta:
                    continue
                ucol = meta["utility"]
                if ucol is None or ucol not in row.index:
                    continue
                try:
                    u = float(row[ucol])
                except Exception:
                    continue
                if np.isfinite(u) and u > best_u:
                    best_u = u
                    best_m = method
            if best_m is not None and np.isfinite(best_u):
                out_rows.append({
                    "dataset": ds,
                    "index_in_dataset": idx,
                    "q": q,
                    "best_method": best_m,
                    "best_utility": best_u,
                })

    out_df = pd.DataFrame(out_rows, columns=["dataset","index_in_dataset","q","best_method","best_utility"])
    out_df.to_csv(args.out, index=False)
    print(f"Wrote {len(out_df)} rows to {args.out}")

if __name__ == "__main__":
    main()
