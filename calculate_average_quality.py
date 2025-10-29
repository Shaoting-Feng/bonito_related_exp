#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute average ROUGE-L scores per method from the scored CSV.

The input CSV should already contain numeric values for all *_answer{i} columns,
as produced by evaluate_rougel.py.

It will print mean score for each method, ignoring NaN cells.
"""

import pandas as pd
import argparse
import re

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Input CSV with scores.")
    return ap.parse_args()

def main():
    args = parse_args()
    df = pd.read_csv(args.in_csv)

    # Find all methods by grouping prefixes before "_answer"
    pattern = re.compile(r"^(.*?)_answer\d+$")
    method_to_cols = {}
    for c in df.columns:
        m = pattern.match(c)
        if m:
            method = m.group(1)  # e.g., 'base', 'duo_0p75', 'kvzip_0p5'
            method_to_cols.setdefault(method, []).append(c)

    print("Detected methods:", ", ".join(sorted(method_to_cols)))

    results = []
    for method, cols in sorted(method_to_cols.items()):
        # Select only numeric columns
        numeric = pd.to_numeric(df[cols].stack(), errors="coerce")
        avg = numeric.mean()
        results.append((method, avg))

    print("\n=== Average ROUGE-L Scores ===")
    for method, avg in results:
        print(f"{method:15s} : {avg:.4f}")

if __name__ == "__main__":
    main()
