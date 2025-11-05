#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Find the best method for each (dataset, index_in_dataset, question) when the CSV
stores utilities directly in columns named: <method>_answer{q}.

There are NO *_utility{q} columns.

Input must have: dataset, index_in_dataset

Output CSV: dataset,index_in_dataset,q,best_method,best_utility
"""

import argparse
import re
import pandas as pd
import numpy as np

ANSWER_RE = re.compile(r"^(?P<method>.+)_answer(?P<q>\d+)$")

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="Path to CSV (utilities in *_answer{q})")
    ap.add_argument("--out", required=True, help="Path to write output CSV")
    return ap.parse_args()

def build_util_map(cols):
    """
    Map available utility columns:
      util_map[method][q] = column_name (where column stores the utility)
    Also returns the set of all question indices seen in headers.
    """
    util_map = {}
    q_seen = set()
    for c in cols:
        m = ANSWER_RE.match(c)
        if not m:
            continue
        method = m.group("method")
        q = int(m.group("q"))
        util_map.setdefault(method, {})[q] = c
        q_seen.add(q)
    if not util_map:
        raise ValueError("No '<method>_answer{q}' columns found.")
    return util_map, sorted(q_seen)

def main():
    args = parse_args()
    df = pd.read_csv(args.answers)

    # Required keys
    for col in ["dataset", "index_in_dataset"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    util_map, all_q = build_util_map(list(df.columns))

    out_rows = []
    for _, row in df.iterrows():
        ds = row["dataset"]
        idx = row["index_in_dataset"]

        # Detect which questions are valid for THIS row:
        # a question q is valid if at least one method has a finite/non-NaN value for that q.
        row_qs = []
        for q in all_q:
            has_any = False
            for perq in util_map.values():
                col = perq.get(q)
                if not col:
                    continue
                val = row.get(col)
                if pd.notna(val):
                    try:
                        if np.isfinite(float(val)):
                            has_any = True
                            break
                    except Exception:
                        # non-parsable -> treat as missing
                        pass
            if has_any:
                row_qs.append(q)

        # Per-question best among available methods
        for q in row_qs:
            best_m, best_u = None, -np.inf
            for method, perq in util_map.items():
                col = perq.get(q)
                if not col:
                    continue
                try:
                    u = float(row[col])
                except Exception:
                    continue
                if np.isfinite(u) and u > best_u:
                    best_u, best_m = u, method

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
