#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute pairwise semantic similarity between questions for each row.

Supports variable-width question columns:
  dataset, index_in_dataset, context, length, num_questions, question1..questionK

Per row, we only consider question1..questionN where:
  N = value in 'num_questions' (if present), otherwise all detected questionN columns
Empty/whitespace questions are skipped.

Output columns:
  dataset, index_in_dataset, num_questions, and similarity columns:
    sim_q1_q2, sim_q1_q3, ..., sim_q{i}_q{j} for all i<j up to the GLOBAL max
    detected question index (schema is fixed; missing pairs are NaN).

Usage:
  python3 questions_similarity.py --in input.csv --out output.csv
  # Optional model override:
  python3 questions_similarity.py --in input.csv --out output.csv --model all-MiniLM-L12-v2
"""

import argparse
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    print("ERROR: You need the 'sentence-transformers' package.\n"
          "Install with: pip install -U sentence-transformers", file=sys.stderr)
    raise

_QCOL_RE = re.compile(r"^question(\d+)$")


def _normalize(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    s = str(s).strip()
    return s if s else None


def _detect_question_indices(columns: Sequence[str]) -> List[int]:
    """Find all questionN columns and return a sorted list of N as ints (stable numeric order)."""
    idxs = []
    for c in columns:
        m = _QCOL_RE.match(c)
        if m:
            idxs.append(int(m.group(1)))
    return sorted(set(idxs))


def _row_active_q_indices(row: pd.Series, all_q_idxs: List[int]) -> List[int]:
    """
    Decide which question indices to use for THIS row:
      - If num_questions present & valid, keep only <= num_questions
      - Drop indices where the cell is empty/whitespace
    """
    q_idxs = list(all_q_idxs)

    # Bound by num_questions if present & valid
    if "num_questions" in row and pd.notna(row["num_questions"]):
        try:
            n = int(row["num_questions"])
            q_idxs = [i for i in q_idxs if i <= n]
        except Exception:
            # If unparsable, fall back to using all detected indices
            pass

    # Keep only non-empty cells
    kept = []
    for i in q_idxs:
        q = _normalize(row.get(f"question{i}", None))
        if q is not None:
            kept.append(i)
    return kept


def _encode_questions(model: SentenceTransformer, row: pd.Series, q_idxs: List[int]) -> Dict[int, np.ndarray]:
    """Return {q_index -> unit-norm embedding} for the given row and indices."""
    if not q_idxs:
        return {}
    texts = [str(row[f"question{i}"]).strip() for i in q_idxs]
    embs = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return {q_idxs[k]: embs[k] for k in range(len(q_idxs))}


def _pair_cols(max_q_idx: int) -> List[Tuple[int, int]]:
    """All i<j pairs up to max_q_idx, preserving numeric order."""
    return [(i, j) for i in range(1, max_q_idx + 1) for j in range(i + 1, max_q_idx + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Path to input CSV")
    ap.add_argument("--out", dest="out_csv", required=True, help="Path to output CSV")
    ap.add_argument("--model", default="all-MiniLM-L6-v2",
                    help="SentenceTransformer model name (default: all-MiniLM-L6-v2)")
    args = ap.parse_args()

    # Load data
    df = pd.read_csv(args.in_csv)

    # Required ids
    missing_meta = [c for c in ["dataset", "index_in_dataset"] if c not in df.columns]
    if missing_meta:
        raise ValueError(f"Missing required columns in input CSV: {missing_meta}")

    # Detect all questionN columns present globally
    all_q_idxs = _detect_question_indices(df.columns)
    if not all_q_idxs:
        raise ValueError("No questionN columns detected (e.g., question1, question2, ...).")

    max_q_idx = max(all_q_idxs)
    pair_cols = _pair_cols(max_q_idx)
    sim_col_names = [f"sim_q{i}_q{j}" for (i, j) in pair_cols]

    # Load model once
    model = SentenceTransformer(args.model)

    # Build output rows
    out_records = []
    for _, row in df.iterrows():
        q_idxs = _row_active_q_indices(row, all_q_idxs)
        embs = _encode_questions(model, row, q_idxs)

        rec = {
            "dataset": row["dataset"],
            "index_in_dataset": row["index_in_dataset"],
            "num_questions": row["num_questions"] if "num_questions" in row else np.nan,
        }

        # Fill similarities (NaN if either side missing for this row)
        for (i, j) in pair_cols:
            col = f"sim_q{i}_q{j}"
            if i in embs and j in embs:
                rec[col] = float(np.dot(embs[i], embs[j]))  # unit vectors => cosine = dot
            else:
                rec[col] = np.nan

        out_records.append(rec)

    out_df = pd.DataFrame.from_records(
        out_records,
        columns=["dataset", "index_in_dataset", "num_questions"] + sim_col_names,
    )
    out_df.to_csv(args.out_csv, index=False)
    print(f"Wrote similarities to: {args.out_csv}")
    print(f"Global question index range: 1..{max_q_idx}")
    print("Per-row pairs are computed only for non-empty questions within 'num_questions' (if present); others are NaN.")

if __name__ == "__main__":
    main()
