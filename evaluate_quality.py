#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate model answers against base answers using ROUGE-L (LCS-F1) and replace texts with scores.

Input CSV columns include (at least):
  dataset, index_in_dataset, context, length, num_questions, question1..questionK,
  base_answer1..base_answerK,
  and any number of other answer columns that match '*_answer{i}' (e.g., duo_0p75_answer1, kvzip_0p5_answer43, ...)

Behavior:
- For each row and each question i found from existing 'base_answer{i}' columns:
    * reference = base_answer{i}
    * For every other column whose name ends with 'answer{i}' and does NOT start with 'base_':
         - compute ROUGE-L (LCS-F1) between that cell and reference
         - replace the text with the score (float, rounded to 4 decimals)
- By default, base_answer{i} are left as-is (text). Use --overwrite-base to set them to 1.0.

Usage:
  python evaluate_rougel.py --in input.csv --out output.csv
  # Optional flags:
  --lower                 : lowercase before scoring (default on)
  --no-lower              : keep original casing
  --strip-punct           : strip basic punctuation before scoring
  --keep-empty-zero       : if hypothesis is empty -> score 0.0 even if ref present (default on)
  --overwrite-base        : also replace base_answer{i} with 1.0
"""

import argparse
import math
import re
import string
from typing import List, Tuple, Iterable, Dict

import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Path to input CSV.")
    ap.add_argument("--out", dest="out_csv", required=True, help="Path to output CSV.")
    ap.add_argument("--lower", dest="lower", action="store_true", default=True,
                    help="Lowercase before scoring (default: True).")
    ap.add_argument("--no-lower", dest="lower", action="store_false",
                    help="Disable lowercasing.")
    ap.add_argument("--strip-punct", action="store_true", default=False,
                    help="Strip basic punctuation before scoring.")
    ap.add_argument("--keep-empty-zero", action="store_true", default=True,
                    help="Empty hypothesis -> 0.0 (default: True).")
    ap.add_argument("--overwrite-base", action="store_true", default=False,
                    help="Also overwrite base_answer{i} cells with 1.0.")
    return ap.parse_args()


_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def preprocess(text: str, lower: bool = True, strip_punct: bool = False) -> List[str]:
    """Tokenize a string into whitespace-separated tokens with optional casing and punctuation handling."""
    if text is None:
        return []
    if not isinstance(text, str):
        text = str(text)
    s = text.strip()
    if lower:
        s = s.lower()
    if strip_punct:
        s = s.translate(_PUNCT_TABLE)
    # Split on whitespace; collapse multiple spaces
    tokens = s.split()
    return tokens


def lcs_length(a: List[str], b: List[str]) -> int:
    """Compute length of the Longest Common Subsequence between token lists a and b."""
    # DP with rolling rows to reduce memory
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    prev = [0] * (m + 1)
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev, curr = curr, prev
    return prev[m]


def rouge_l_f1(ref_tokens: List[str], hyp_tokens: List[str]) -> float:
    """Compute ROUGE-L F1 using LCS-based precision/recall."""
    if len(ref_tokens) == 0 and len(hyp_tokens) == 0:
        return 1.0  # both empty -> perfect
    if len(ref_tokens) == 0 or len(hyp_tokens) == 0:
        return 0.0
    lcs = lcs_length(ref_tokens, hyp_tokens)
    if lcs == 0:
        return 0.0
    p = lcs / len(hyp_tokens)
    r = lcs / len(ref_tokens)
    if p == 0.0 and r == 0.0:
        return 0.0
    return (2 * p * r) / (p + r)


ANSWER_SUFFIX_RE = re.compile(r"answer(\d+)$")
BASE_PREFIX = "base_"


def collect_question_indices(columns: Iterable[str]) -> List[int]:
    """Find all question indices i for which 'base_answer{i}' exists."""
    idxs = []
    for col in columns:
        m = ANSWER_SUFFIX_RE.search(col)
        if m and col.startswith(BASE_PREFIX):
            idxs.append(int(m.group(1)))
    return sorted(set(idxs))


def columns_for_question(columns: Iterable[str], q_idx: int) -> Tuple[str, List[str]]:
    """
    For a question index, return:
      - base column name 'base_answer{q_idx}'
      - list of all other columns ending with 'answer{q_idx}' but not starting with 'base_'
    """
    base = f"base_answer{q_idx}"
    others = []
    suffix = f"answer{q_idx}"
    for c in columns:
        if c.endswith(suffix) and not c.startswith(BASE_PREFIX):
            others.append(c)
    return base, sorted(others)


def main():
    args = parse_args()
    df = pd.read_csv(args.in_csv)
    cols = list(df.columns)

    # Determine question indices by presence of base_answer{i}
    q_indices = collect_question_indices(cols)
    if not q_indices:
        raise ValueError("No 'base_answer{i}' columns found in the CSV.")

    # Build per-question column mappings
    per_q_cols: Dict[int, Tuple[str, List[str]]] = {}
    total_targets = 0
    for qi in q_indices:
        base_col, other_cols = columns_for_question(cols, qi)
        if base_col not in df.columns:
            # Shouldn't happen due to how q_indices was discovered, but guard anyway
            continue
        per_q_cols[qi] = (base_col, other_cols)
        total_targets += len(other_cols)

    if total_targets == 0:
        print("No non-base answer columns detected; nothing to evaluate.")
        # Optionally still write out df unchanged
        df.to_csv(args.out_csv, index=False)
        return

    # Process row by row to avoid pandas fragmentation
    for ridx in range(len(df)):
        row = df.iloc[ridx]
        for qi, (base_col, other_cols) in per_q_cols.items():
            ref_text = row.get(base_col, None)
            ref_tokens = preprocess(ref_text, lower=args.lower, strip_punct=args.strip_punct)
            # If reference missing/empty, set all targets to NaN (cannot score)
            if len(ref_tokens) == 0:
                for oc in other_cols:
                    df.iat[ridx, df.columns.get_loc(oc)] = float("nan")
                if args.overwrite_base and base_col in df.columns:
                    df.iat[ridx, df.columns.get_loc(base_col)] = float("nan")
                continue

            # Score all other columns for this question
            for oc in other_cols:
                hyp_text = row.get(oc, None)
                hyp_tokens = preprocess(hyp_text, lower=args.lower, strip_punct=args.strip_punct)
                if args.keep_empty_zero and len(hyp_tokens) == 0:
                    score = 0.0
                else:
                    score = rouge_l_f1(ref_tokens, hyp_tokens)
                df.iat[ridx, df.columns.get_loc(oc)] = round(float(score), 4)

            # Optionally set base to 1.0
            if args.overwrite_base and base_col in df.columns:
                df.iat[ridx, df.columns.get_loc(base_col)] = 1.0

        if (ridx + 1) % 50 == 0:
            print(f"Processed {ridx + 1}/{len(df)} rows...")

    # Write output
    df.to_csv(args.out_csv, index=False)
    print(f"Done. Wrote scores to: {args.out_csv}")


if __name__ == "__main__":
    main()
