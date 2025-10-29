#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot similarity (x) vs utility_diff (y) from a pairs CSV.

Input CSV schema (required):
  dataset,index_in_dataset,q_i,q_j,similarity,utility_diff

Outputs:
  --per-q-pdf       Multipage PDF: one page per (dataset, index_in_dataset, q_i)
  --per-context-pdf Multipage PDF: one page per (dataset, index_in_dataset)
  --all-pdf         Single-page PDF with all points

Each scatter includes an 'average line' computed by binning x (similarity) and
plotting the mean y (utility_diff) per bin.
"""

import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Input CSV path")
    ap.add_argument("--per-q-pdf", default="per_question_plots.pdf",
                    help="Output PDF for per-(context, question) plots (default: per_question_plots.pdf)")
    ap.add_argument("--per-context-pdf", default="per_context_plots.pdf",
                    help="Output PDF for per-context plots (default: per_context_plots.pdf)")
    ap.add_argument("--all-pdf", default="all_points_plot.pdf",
                    help="Output PDF for the combined plot (default: all_points_plot.pdf)")
    ap.add_argument("--bins", type=int, default=20,
                    help="Number of bins for average line (default: 20)")
    ap.add_argument("--dpi", type=int, default=150, help="Figure DPI (default: 150)")
    ap.add_argument("--width", type=float, default=7.0, help="Figure width in inches (default: 7.0)")
    ap.add_argument("--height", type=float, default=5.0, help="Figure height in inches (default: 5.0)")
    return ap.parse_args()


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    req = ["dataset", "index_in_dataset", "q_i", "q_j", "similarity", "utility_diff"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Coerce and drop invalid rows
    out = df.copy()
    out["similarity"] = pd.to_numeric(out["similarity"], errors="coerce")
    out["utility_diff"] = pd.to_numeric(out["utility_diff"], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["similarity", "utility_diff"])
    return out


def _binned_average_line(x: np.ndarray, y: np.ndarray, bins: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return (x_centers, y_means) for an average line; None if not enough data."""
    if x.size < 2:
        return None

    x_min, x_max = np.nanmin(x), np.nanmax(x)
    if not np.isfinite(x_min) or not np.isfinite(x_max):
        return None
    if x_max <= x_min:
        # All x the same: single bin -> single mean point
        return np.array([x_min]), np.array([np.nanmean(y)])

    # Equal-width bins
    edges = np.linspace(x_min, x_max, bins + 1)
    inds = np.digitize(x, edges, right=False)  # bin index in [1..bins+1)
    # clamp to [1..bins]
    inds = np.clip(inds, 1, bins)

    x_centers = 0.5 * (edges[:-1] + edges[1:])
    y_means = np.full(bins, np.nan, dtype=float)

    for b in range(1, bins + 1):
        mask = inds == b
        if not np.any(mask):
            continue
        y_means[b - 1] = np.nanmean(y[mask])

    # drop bins with no data to avoid gaps at ends
    valid = np.isfinite(y_means)
    if not np.any(valid):
        return None
    return x_centers[valid], y_means[valid]


def _scatter_with_avg(ax, x, y, bins, title: str):
    ax.scatter(x, y, s=10)  # default styling, no specific colors
    avg = _binned_average_line(x, y, bins)
    if avg is not None:
        xb, yb = avg
        # line for binned average (keep default color, no explicit style)
        ax.plot(xb, yb, linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("similarity")
    ax.set_ylabel("utility_diff")
    ax.grid(True, alpha=0.3)


def plot_per_question(df: pd.DataFrame, out_pdf: str, bins: int, figsize, dpi: int):
    groups = df.groupby(["dataset", "index_in_dataset", "q_i"], sort=False)
    if len(groups) == 0:
        # create an empty PDF with a note
        with PdfPages(out_pdf) as pdf:
            fig = plt.figure(figsize=figsize, dpi=dpi)
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "No per-(context, question) data to plot.", ha="center", va="center")
            ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)
        return

    with PdfPages(out_pdf) as pdf:
        for (ds, idx, qi), g in groups:
            x = g["similarity"].to_numpy()
            y = g["utility_diff"].to_numpy()
            fig = plt.figure(figsize=figsize, dpi=dpi)
            ax = fig.add_subplot(111)
            title = f"Per (context, question): dataset={ds}, index={idx}, q_i={qi}"
            _scatter_with_avg(ax, x, y, bins, title)
            pdf.savefig(fig)
            plt.close(fig)


def plot_per_context(df: pd.DataFrame, out_pdf: str, bins: int, figsize, dpi: int):
    groups = df.groupby(["dataset", "index_in_dataset"], sort=False)
    if len(groups) == 0:
        with PdfPages(out_pdf) as pdf:
            fig = plt.figure(figsize=figsize, dpi=dpi)
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "No per-context data to plot.", ha="center", va="center")
            ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)
        return

    with PdfPages(out_pdf) as pdf:
        for (ds, idx), g in groups:
            x = g["similarity"].to_numpy()
            y = g["utility_diff"].to_numpy()
            fig = plt.figure(figsize=figsize, dpi=dpi)
            ax = fig.add_subplot(111)
            title = f"Per context: dataset={ds}, index={idx}"
            _scatter_with_avg(ax, x, y, bins, title)
            pdf.savefig(fig)
            plt.close(fig)


def plot_all(df: pd.DataFrame, out_pdf: str, bins: int, figsize, dpi: int):
    x = df["similarity"].to_numpy()
    y = df["utility_diff"].to_numpy()
    with PdfPages(out_pdf) as pdf:
        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111)
        title = f"All points (N={len(df)})"
        _scatter_with_avg(ax, x, y, bins, title)
        pdf.savefig(fig)
        plt.close(fig)


def main():
    args = parse_args()
    in_path = Path(args.in_csv)
    if not in_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {in_path}")

    df = pd.read_csv(in_path)
    df = _clean_df(df)

    figsize = (args.width, args.height)

    # 1) per-(context, question)
    plot_per_question(df, args.per_q_pdf, args.bins, figsize, args.dpi)

    # 2) per-context
    plot_per_context(df, args.per_context_pdf, args.bins, figsize, args.dpi)

    # 3) all points
    plot_all(df, args.all_pdf, args.bins, figsize, args.dpi)

    print("Done.")
    print(f"- Per-(context, question) PDF: {args.per_q_pdf}")
    print(f"- Per-context PDF: {args.per_context_pdf}")
    print(f"- All-points PDF: {args.all_pdf}")


if __name__ == "__main__":
    main()
