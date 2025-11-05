#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Choose a question's method by copying the best_method from its most similar neighbor,
then evaluate accuracy overall, under similarity thresholds, and per-bin.

New:
- --bins / --bin-edges to compute per-bin accuracy and counts.
- Outputs:
    accuracy_plot.png,
    bin_summary.csv,
    bin_accuracy.png,
    bin_counts.png
(Additionally writes predictions.csv and summary.csv. A diagnostic bin_nan_rows.csv is saved silently.)
"""

import argparse
import os
import re
import sys
from typing import Dict, Tuple, Optional, List

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


SIM_PREFIX = "sim_q"
SIM_SEP = "_q"
_Q_RE = re.compile(r"(\d+)")

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", required=True, help="Path to first CSV (best methods per question).")
    ap.add_argument("--second", required=True, help="Path to second CSV (pairwise similarities).")
    ap.add_argument("--out-dir", required=True, help="Directory to write outputs.")
    ap.add_argument("--thresholds", default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
                    help="Comma-separated similarity thresholds for >= filtering.")
    # --- new binning options ---
    ap.add_argument("--bins", type=int, default=10,
                    help="Number of equal-width bins over [min(top_sim), max(top_sim)]. Ignored if --bin-edges is set.")
    ap.add_argument("--bin-edges", type=str, default=None,
                    help="Comma-separated bin edges, e.g. '0,0.2,0.4,0.6,0.8,1'. Left-closed, right-open.")
    return ap.parse_args()

def ensure_out_dir(path: str):
    os.makedirs(path, exist_ok=True)

def parse_q_to_int(qval) -> Optional[int]:
    if pd.isna(qval):
        return None
    if isinstance(qval, (int, np.integer)):
        return int(qval)
    s = str(qval)
    m = _Q_RE.search(s)
    return int(m.group(1)) if m else None

def build_best_method_map(df_first: pd.DataFrame) -> Dict[Tuple[str, str, int], str]:
    mapping = {}
    for _, row in df_first.iterrows():
        ds = str(row["dataset"])
        idx = str(row["index_in_dataset"])
        q_idx = parse_q_to_int(row["q"])
        if q_idx is None:
            continue
        mapping[(ds, idx, q_idx)] = str(row["best_method"])
    return mapping

def get_sim_col_name(i: int, j: int) -> str:
    a, b = sorted((i, j))
    return f"{SIM_PREFIX}{a}{SIM_SEP}{b}"

def row_top_neighbor(row: pd.Series, i: int, num_q: int) -> Tuple[Optional[int], float]:
    best_j = None
    best_sim = float("-inf")
    for j in range(1, num_q + 1):
        if j == i:
            continue
        col = get_sim_col_name(i, j)
        if col not in row.index:
            continue
        val = row[col]
        if pd.isna(val):
            continue
        try:
            sim = float(val)
        except Exception:
            continue
        if sim > best_sim:
            best_sim = sim
            best_j = j
    return best_j, best_sim

def compute_threshold_summary(df_pred: pd.DataFrame, thresholds: List[float]) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        df_use = df_pred[df_pred["top_sim"].astype(float) >= t]
        n = int(df_use.shape[0])
        correct = int(df_use["correct"].sum()) if n > 0 else 0
        acc = (correct / n) if n > 0 else np.nan
        rows.append({"threshold": t, "n": n, "correct": correct, "accuracy": acc})
    # ALL row
    n_all = int(df_pred.shape[0])
    correct_all = int(df_pred["correct"].sum())
    acc_all = correct_all / n_all if n_all > 0 else np.nan
    rows.append({"threshold": -np.inf, "n": n_all, "correct": correct_all, "accuracy": acc_all})
    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)

def make_threshold_plot(df_summary: pd.DataFrame, out_path: str):
    df_plot = df_summary[df_summary["threshold"] > -1e30].copy()
    plt.figure()
    plt.plot(df_plot["threshold"], df_plot["accuracy"], marker="o")
    plt.xlabel("Similarity threshold (≥ t)")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Similarity Threshold")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()

def parse_bin_edges_arg(arg: Optional[str]) -> Optional[np.ndarray]:
    if not arg:
        return None
    edges = []
    for x in arg.split(","):
        x = x.strip()
        if x == "":
            continue
        edges.append(float(x))
    edges = np.array(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError("--bin-edges must have at least 2 numbers.")
    if not np.all(np.diff(edges) > 0):
        raise ValueError("--bin-edges must be strictly increasing.")
    return edges

def compute_bin_summary(df_pred: pd.DataFrame, bins: int, bin_edges_arg: Optional[str]) -> pd.DataFrame:
    df = df_pred.dropna(subset=["top_sim"]).copy()
    if df.empty:
        return pd.DataFrame(columns=["left","right","mid","n","correct","accuracy"])

    # Decide bin edges
    custom_edges = parse_bin_edges_arg(bin_edges_arg)
    if custom_edges is not None:
        edges = custom_edges
        left_closed = True
    else:
        smin = float(df["top_sim"].min())
        smax = float(df["top_sim"].max())
        if smin == smax:  # avoid zero-width
            smin -= 1e-6
            smax += 1e-6
        edges = np.linspace(smin, smax, bins + 1)
        left_closed = True

    # pd.cut: include_lowest ensures the first bin includes smin
    cats = pd.cut(
        df["top_sim"].astype(float),
        bins=edges,
        right=True,                # include right edge: last bin is (left, right]
        include_lowest=True
    )
    df["sim_bin"] = cats

    g = df.groupby("sim_bin", dropna=False)
    out = g.agg(n=("correct", "size"),
                correct=("correct", "sum"),
                accuracy=("correct", "mean")).reset_index()

    # Extract numeric left/right for plotting centers
    lefts = []
    rights = []
    for c in out["sim_bin"]:
        if pd.isna(c):
            lefts.append(np.nan)
            rights.append(np.nan)
        else:
            lefts.append(float(c.left))
            rights.append(float(c.right))
    out["left"] = lefts
    out["right"] = rights
    out["mid"] = (out["left"] + out["right"]) / 2.0

    # Reorder columns
    out = out[["left","right","mid","n","correct","accuracy"]]
    return out.sort_values("left").reset_index(drop=True)

def plot_bin_accuracy(df_bins: pd.DataFrame, out_path: str):
    # Bar chart: accuracy per bin
    labels = [f"[{l:.2f},{r:.2f})" if (pd.notna(l) and pd.notna(r)) else "NaN" 
              for l, r in zip(df_bins["left"], df_bins["right"])]
    x = np.arange(len(labels))
    acc = df_bins["accuracy"].astype(float).to_numpy()

    plt.figure()
    plt.bar(x, acc)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylabel("Accuracy")
    plt.xlabel("Similarity bin")
    plt.title("Per-bin Accuracy")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()

def plot_bin_counts(df_bins: pd.DataFrame, out_path: str):
    labels = [f"[{l:.2f},{r:.2f})" if (pd.notna(l) and pd.notna(r)) else "NaN" 
              for l, r in zip(df_bins["left"], df_bins["right"])]
    x = np.arange(len(labels))
    n = df_bins["n"].astype(int).to_numpy()

    plt.figure()
    plt.bar(x, n)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylabel("Count")
    plt.xlabel("Similarity bin")
    plt.title("Per-bin Sample Count")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()

def main():
    args = parse_args()
    ensure_out_dir(args.out_dir)

    # thresholds
    try:
        thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip() != ""]
    except Exception as e:
        print(f"ERROR parsing --thresholds: {e}", file=sys.stderr)
        sys.exit(2)
    thresholds = sorted(set(thresholds))

    # Load CSVs
    df_first = pd.read_csv(args.first)
    df_sims  = pd.read_csv(args.second)

    required_first = {"dataset", "index_in_dataset", "q", "best_method", "best_utility"}
    missing_first = required_first - set(df_first.columns)
    if missing_first:
        raise ValueError(f"--first is missing required columns: {sorted(missing_first)}")

    required_second = {"dataset", "index_in_dataset", "num_questions"}
    missing_second = required_second - set(df_sims.columns)
    if missing_second:
        raise ValueError(f"--second is missing required columns: {sorted(missing_second)}")

    # Build truth map
    best_map = build_best_method_map(df_first)

    # Evaluate predictions
    records = []
    for _, row in df_sims.iterrows():
        ds = str(row["dataset"])
        idx = str(row["index_in_dataset"])
        num_q_val = row["num_questions"]
        try:
            num_q = int(num_q_val)
        except Exception:
            num_q = int(float(num_q_val))

        for i in range(1, num_q + 1):
            j_star, s_star = row_top_neighbor(row, i, num_q)
            true_method = best_map.get((ds, idx, i), None)
            pred_method = best_map.get((ds, idx, j_star), None) if j_star is not None else None
            correct = (pred_method is not None and true_method is not None and pred_method == true_method)

            records.append({
                "dataset": ds,
                "index_in_dataset": idx,
                "q": i,
                "true_best_method": true_method,
                "pred_method": pred_method,
                "top_sim": (s_star if s_star != float("-inf") else np.nan),
                "top_neighbor_q": j_star,
                "correct": int(bool(correct)),
            })

    df_pred = pd.DataFrame(records)

    # Write predictions
    pred_path = os.path.join(args.out_dir, "predictions.csv")
    df_pred.to_csv(pred_path, index=False)

    # --- threshold summary + plot ---
    df_summary = compute_threshold_summary(df_pred, thresholds)
    summary_path = os.path.join(args.out_dir, "summary.csv")
    df_summary.to_csv(summary_path, index=False)
    threshold_plot_path = os.path.join(args.out_dir, "accuracy_plot.png")
    make_threshold_plot(df_summary, threshold_plot_path)

    # --- per-bin summary + plots ---
    df_bins = compute_bin_summary(df_pred, bins=args.bins, bin_edges_arg=args.bin_edges)
    bin_csv_path = os.path.join(args.out_dir, "bin_summary.csv")
    df_bins.to_csv(bin_csv_path, index=False)

    bin_acc_plot = os.path.join(args.out_dir, "bin_accuracy.png")
    plot_bin_accuracy(df_bins, bin_acc_plot)

    bin_cnt_plot = os.path.join(args.out_dir, "bin_counts.png")
    plot_bin_counts(df_bins, bin_cnt_plot)

    # --- Silent diagnostic: which rows became NaN bins (if any) ---
    df_tmp = df_pred.dropna(subset=["top_sim"]).copy()
    custom_edges = parse_bin_edges_arg(args.bin_edges)
    if custom_edges is not None:
        edges = custom_edges
    else:
        if not df_tmp.empty:
            smin = float(df_tmp["top_sim"].min())
            smax = float(df_tmp["top_sim"].max())
            if smin == smax:
                smin -= 1e-6
                smax += 1e-6
            edges = np.linspace(smin, smax, args.bins + 1)
        else:
            edges = np.array([0.0, 1.0], dtype=float)  # fallback, unused if empty

    if not df_tmp.empty:
        cats_diag = pd.cut(
            df_tmp["top_sim"].astype(float),
            bins=edges,
            right=True,           # include right edge
            include_lowest=True
        )
        mask_nan = cats_diag.isna()
        df_nan = df_tmp.loc[mask_nan, ["dataset", "index_in_dataset", "q", "top_sim", "top_neighbor_q"]].copy()
        if edges.size >= 2:
            df_nan["last_edge_minus_one"] = edges[-2]
            df_nan["last_edge"] = edges[-1]
        nan_out = os.path.join(args.out_dir, "bin_nan_rows.csv")
        df_nan.to_csv(nan_out, index=False)
        # no prints (silent)

    print("Wrote:")
    print(f"  {pred_path}")
    print(f"  {summary_path}")
    print(f"  {threshold_plot_path}")
    print(f"  {bin_csv_path}")
    print(f"  {bin_acc_plot}")
    print(f"  {bin_cnt_plot}")

if __name__ == "__main__":
    main()
