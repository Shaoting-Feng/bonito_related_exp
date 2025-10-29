#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Clean and re-pack questions from an Excel file.

Input XLSX columns (required):
  dataset, index_in_dataset, context, length, question1..question50

For each row:
  - Drop empty/whitespace-only question cells.
  - Deduplicate questions within the row (case-sensitive after trimming).
  - Shift remaining questions left (question1, question2, ...).
  - Add 'num_questions' column right after 'length' (i.e., before questions).
  - Drop rows that have 0 valid questions.

Output CSV:
  - Keeps: dataset, index_in_dataset, context, length, num_questions,
           question1..questionK
    where K is the maximum number of valid questions across all remaining rows.
  - If a row has fewer than K questions, trailing question columns are empty.

Usage:
  python3 pack_questions.py --in in.xlsx --out out.csv [--sheet Sheet1]
"""

import argparse
import re
from typing import List
import pandas as pd

REQUIRED_BASE_COLS = ["dataset", "index_in_dataset", "context", "length"]
QUESTION_PREFIX = "question"
QUESTION_COLS = [f"{QUESTION_PREFIX}{i}" for i in range(1, 51)]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_xlsx", required=True,
                    help="Path to input .xlsx file.")
    ap.add_argument("--out", dest="out_csv", required=True,
                    help="Path to output .csv file.")
    ap.add_argument("--sheet", dest="sheet_name", default=None,
                    help="Optional Excel sheet name (defaults to first sheet).")
    return ap.parse_args()


def _normalize_cell(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    return "" if s == "" or s.lower() == "nan" else s


def collect_question_columns(df: pd.DataFrame) -> List[str]:
    present = [c for c in QUESTION_COLS if c in df.columns]
    pat = re.compile(rf"^{re.escape(QUESTION_PREFIX)}(\d+)$")
    extra = []
    for c in df.columns:
        m = pat.match(c)
        if m:
            n = int(m.group(1))
            if n > 50:
                extra.append((n, c))
    extra.sort()
    present += [c for _, c in extra]
    return present


def process_row(row: pd.Series, qcols: List[str]) -> List[str]:
    seen = set()
    packed = []
    for qc in qcols:
        q = _normalize_cell(row.get(qc, ""))
        if not q:
            continue
        if q not in seen:
            seen.add(q)
            packed.append(q)
    return packed


def main():
    args = parse_args()

    # Read Excel (handle multi-sheet automatically)
    data = pd.read_excel(args.in_xlsx, sheet_name=args.sheet_name or None, engine="openpyxl")
    if isinstance(data, dict):
        first_sheet = next(iter(data))
        df = data[first_sheet]
    else:
        df = data

    # Check required columns
    missing = [c for c in REQUIRED_BASE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    qcols = collect_question_columns(df)
    if not qcols:
        raise ValueError("No question columns found (expected question1..question50).")

    # Process rows
    cleaned_rows = []
    for _, row in df.iterrows():
        qs = process_row(row, qcols)
        if len(qs) == 0:
            continue  # skip rows with no valid questions
        cleaned_rows.append((row, qs))

    if not cleaned_rows:
        print("[WARN] No valid rows found with non-empty questions.")
        return

    max_q = max(len(qs) for _, qs in cleaned_rows)

    # Build output DataFrame
    out_cols = REQUIRED_BASE_COLS + ["num_questions"] + [f"{QUESTION_PREFIX}{i}" for i in range(1, max_q + 1)]
    out = pd.DataFrame(columns=out_cols)

    # Fill base columns
    out[REQUIRED_BASE_COLS] = [r[REQUIRED_BASE_COLS] for r, _ in cleaned_rows]
    out["num_questions"] = [len(qs) for _, qs in cleaned_rows]

    for i in range(1, max_q + 1):
        col = f"{QUESTION_PREFIX}{i}"
        out[col] = [
            qs[i - 1] if i - 1 < len(qs) else ""
            for _, qs in cleaned_rows
        ]

    out.to_csv(args.out_csv, index=False)
    print(f"[DONE] Wrote {len(out)} rows to {args.out_csv} (max {max_q} questions per row).")


if __name__ == "__main__":
    main()
