#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot per-context, per-method Score (y) vs Rate (x), one line per question, and
concatenate all figures into a single PDF.

Input CSV columns (wide format, one row per context):
  dataset, index_in_dataset, context, length, num_questions,
  question1..question43,
  base_answer1..base_answer43,
  duo_0p75_answer1..duo_0p75_answer43,
  duo_0p5_answer1..,
  duo_0p25_answer1..,
  kvzip_0p7_answer1..,
  kvzip_0p5_answer1..,
  kvzip_0p3_answer1..

Usage (numeric scores already in *_answer* cells):
  python3 plot_score_vs_rate.py --in data.csv --out-pdf charts.pdf --score-mode numeric

Usage (compute ROUGE-L vs base answers; base fixed to 1.0):
  python3 plot_score_vs_rate.py --in data.csv --out-pdf charts.pdf --score-mode rougeL
"""

import argparse
import math
import re
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


# ---------- ROUGE-L (F1) ----------
def _lcs_len(a: List[str], b: List[str]) -> int:
    n, m = len(a), len(b)
    dp = [0] * (m + 1)
    for i in range(1, n + 1):
        prev = 0
        for j in range(1, m + 1):
            tmp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = tmp
    return dp[m]

def rouge_l_f1(ref: str, hyp: str) -> float:
    ref_toks = ref.lower().split()
    hyp_toks = hyp.lower().split()
    if not ref_toks and not hyp_toks:
        return 1.0
    if not ref_toks or not hyp_toks:
        return 0.0
    lcs = _lcs_len(ref_toks, hyp_toks)
    r = lcs / len(ref_toks)
    p = lcs / len(hyp_toks)
    if r + p == 0:
        return 0.0
    return 2 * r * p / (r + p)


# ---------- Helpers ----------
RATE_RE = re.compile(r'^(?P<method>duo|kvzip)_(?P<r>0p[0-9]+(?:_[0-9]+)?)_answer(?P<q>\d+)$')
BASE_RE = re.compile(r'^base_answer(?P<q>\d+)$')

def rate_str_to_float(rate_str: str) -> float:
    # e.g., "0p75" -> 0.75; "0p5" -> 0.5; "0p25" -> 0.25
    return float(rate_str.replace('p', '.').replace('_', ''))

def find_columns(df: pd.DataFrame) -> Tuple[Dict[str, Dict[float, Dict[int, str]]], Dict[int, str]]:
    """
    Returns:
      method_map: {method: {rate: {q_idx: colname}}}
      base_map:   {q_idx: colname}
    """
    method_map: Dict[str, Dict[float, Dict[int, str]]] = {}
    base_map: Dict[int, str] = {}

    for col in df.columns:
        m = RATE_RE.match(col)
        if m:
            method = m.group('method')
            r = rate_str_to_float(m.group('r'))
            q = int(m.group('q'))
            method_map.setdefault(method, {}).setdefault(r, {})[q] = col
            continue
        b = BASE_RE.match(col)
        if b:
            q = int(b.group('q'))
            base_map[q] = col

    # Sort inner rate dicts by numeric rate
    for method in list(method_map.keys()):
        sorted_items = sorted(method_map[method].items(), key=lambda x: x[0])
        method_map[method] = dict(sorted_items)

    return method_map, base_map

def coerce_float(x) -> Optional[float]:
    try:
        if isinstance(x, str) and x.strip() == "":
            return None
        return float(x)
    except Exception:
        return None


def get_num_questions(row: pd.Series, base_map: Dict[int, str]) -> int:
    # Prefer explicit column if present and sensible
    if 'num_questions' in row.index:
        try:
            n = int(row['num_questions'])
            if n > 0:
                return n
        except Exception:
            pass
    # Fallback: max question index appearing in base_map columns that are non-null
    present_qs = [q for q, col in base_map.items() if pd.notna(row.get(col, np.nan))]
    return max(present_qs) if present_qs else (max(base_map.keys()) if base_map else 0)


def extract_scores_for_method(
    row: pd.Series,
    method: str,
    rates: List[float],
    q_indices: List[int],
    base_map: Dict[int, str],
    method_map: Dict[str, Dict[float, Dict[int, str]]],
    score_mode: str
) -> Tuple[List[float], Dict[int, List[Optional[float]]]]:
    """
    Returns:
      xs: list of rates including 0.0 at front
      ys_by_q: dict q_idx -> list of scores aligned to xs
    """
    xs = [0.0] + rates
    ys_by_q: Dict[int, List[Optional[float]]] = {}

    for q in q_indices:
        # Base score at rate 0
        if score_mode == 'numeric':
            base_val = coerce_float(row.get(base_map.get(q), np.nan))
        else:  # rougeL
            base_ans = str(row.get(base_map.get(q), "") if pd.notna(row.get(base_map.get(q), np.nan)) else "")
            base_val = 1.0  # by definition in this mode

        y_vals: List[Optional[float]] = [base_val]

        # Method scores at other rates
        for r in rates:
            col = method_map.get(method, {}).get(r, {}).get(q)
            if not col:
                y_vals.append(None)
                continue
            cell = row.get(col, np.nan)

            if score_mode == 'numeric':
                y_vals.append(coerce_float(cell))
            else:  # rougeL
                hyp = str(cell) if pd.notna(cell) else ""
                y_vals.append(rouge_l_f1(base_ans, hyp))

        ys_by_q[q] = y_vals

    return xs, ys_by_q


def plot_context_method(
    dataset: str,
    idx: str,
    method: str,
    xs: List[float],
    ys_by_q: Dict[int, List[Optional[float]]],
    max_lines_in_legend: int = 20,
    legend: str = "none"  # "none" | "right"
):
    plt.figure(figsize=(10, 6))
    any_plotted = False
    for q in sorted(ys_by_q.keys()):
        ys = ys_by_q[q]
        # drop if all None or NaN
        if all(y is None or (isinstance(y, float) and math.isnan(y)) for y in ys):
            continue
        # For plotting, replace None with np.nan so lines break
        ys_plot = [np.nan if y is None else y for y in ys]
        plt.plot(xs, ys_plot, marker='o', label=f"q{q}")
        any_plotted = True

    plt.xlabel("Rate")
    plt.ylabel("Score")
    plt.title(f"{dataset} / id={idx} — {method.upper()} (Score vs Rate)")
    plt.grid(True, alpha=0.3)

    if any_plotted and legend == "right":
        # Limit legend size to avoid clutter
        handles, labels = plt.gca().get_legend_handles_labels()
        if len(handles) > max_lines_in_legend:
            # Show a trimmed legend
            handles = handles[:max_lines_in_legend]
            labels = labels[:max_lines_in_legend]
            labels[-1] = labels[-1] + " …"
        plt.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)

    plt.tight_layout()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Input CSV path.")
    ap.add_argument("--out-pdf", dest="out_pdf", required=True, help="Output PDF path.")
    ap.add_argument("--score-mode", choices=["numeric", "rougeL"], default="numeric",
                    help="How to derive 'score' from *_answer* cells.")
    ap.add_argument("--legend", choices=["none", "right"], default="none",
                    help="Show a legend at right (may clutter with many questions).")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    method_map, base_map = find_columns(df)
    if not base_map:
        raise ValueError("No base_answer{q} columns found.")
    if not method_map:
        raise ValueError("No method answer columns found (duo_*_answer*, kvzip_*_answer*).")

    # Known methods we’ll plot if present
    methods_to_plot = [m for m in ["duo", "kvzip"] if m in method_map]

    with PdfPages(args.out_pdf) as pdf:
        for _, row in df.iterrows():
            dataset = str(row.get("dataset", "unknown"))
            idx = str(row.get("index_in_dataset", "NA"))

            # Decide how many questions to plot for this row
            n_q = get_num_questions(row, base_map)
            if n_q <= 0:
                continue
            q_indices = list(range(1, n_q + 1))

            for method in methods_to_plot:
                rates = sorted(method_map[method].keys())
                xs, ys_by_q = extract_scores_for_method(
                    row=row,
                    method=method,
                    rates=rates,
                    q_indices=q_indices,
                    base_map=base_map,
                    method_map=method_map,
                    score_mode=args.score_mode
                )
                plot_context_method(dataset, idx, method, xs, ys_by_q, legend=args.legend)
                pdf.savefig()
                plt.close()

    print(f"Wrote {args.out_pdf}")


if __name__ == "__main__":
    main()
