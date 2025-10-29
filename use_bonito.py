#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from bonito import Bonito
from vllm import SamplingParams
from datasets import Dataset
import pandas as pd
import argparse
import sys

EXCLUDE_DATASETS = {"dureader", "vcsum", "multifieldqa_zh"}
NUM_ROWS = 20
NUM_QUESTIONS = 50

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True,
                    help="Input CSV path (must have columns: dataset, index_in_dataset, context, length).")
    ap.add_argument("--out", dest="out_csv", required=True, help="Output CSV path.")
    return ap.parse_args()

def select_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Pick up to NUM_ROWS rows:
       - length in (5000, 9000)
       - exclude datasets in EXCLUDE_DATASETS
       - first, one per dataset (shortest length first)
       - then round-robin additional rows from datasets until NUM_ROWS
    """
    # basic column check
    needed = {"dataset", "index_in_dataset", "context", "length"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {sorted(missing)}")

    # filter by constraints
    cand = df[
        (df["length"] > 5000) &
        (df["length"] < 9000) &
        (~df["dataset"].isin(EXCLUDE_DATASETS))
    ].copy()

    if cand.empty:
        raise ValueError("No rows satisfy the selection constraints.")

    # sort for deterministic, 'shortest-first' selection within each dataset
    cand = cand.sort_values(["dataset", "length", "index_in_dataset"], kind="stable").reset_index(drop=True)

    # group by dataset
    g = cand.groupby("dataset", sort=False, group_keys=False)

    # pass 1: one per dataset
    first_pass = g.head(1).copy()

    if len(first_pass) >= NUM_ROWS:
        return first_pass.head(NUM_ROWS).reset_index(drop=True)

    # build per-dataset tails (rows after the first)
    tails = {ds: grp.iloc[1:].reset_index(drop=True) for ds, grp in g}

    # pass 2: round-robin from tails until reaching NUM_ROWS
    chosen = [*first_pass.itertuples(index=False)]
    need = NUM_ROWS - len(chosen)
    # prepare list of dataset names in the order they appeared in first_pass
    ds_order = list(first_pass["dataset"])

    k = 0
    while need > 0:
        added_this_round = 0
        for ds in ds_order:
            t = tails.get(ds)
            if t is not None and k < len(t):
                chosen.append(t.iloc[k])
                need -= 1
                added_this_round += 1
                if need == 0:
                    break
        if added_this_round == 0:
            # no more rows available in any tail
            break
        k += 1

    if len(chosen) < NUM_ROWS:
        print(f"[WARN] Only {len(chosen)} rows available under constraints (wanted {NUM_ROWS}).",
              file=sys.stderr)

    # back to DataFrame
    chosen_df = pd.DataFrame(chosen).reset_index(drop=True)
    return chosen_df

def main():
    args = parse_args()
    df = pd.read_csv(args.in_csv)

    chosen = select_rows(df)

    bonito = Bonito("BatsResearch/Llama-3.1-8B-bonito-v1")
    sampling_params = SamplingParams(max_tokens=256, top_p=0.95, temperature=0.5, n=NUM_QUESTIONS)

    # Prepare output rows
    out_records = []

    for ridx, row in chosen.iterrows():
        print(f"[INFO] ({ridx+1}/{len(chosen)}) dataset={row['dataset']} "
              f"idx={row['index_in_dataset']} length={row['length']}")
        ds = Dataset.from_pandas(pd.DataFrame([row]))  # single-row HF dataset

        # Generate
        synthetic_dataset = bonito.generate_tasks(
            ds,
            context_col="context",
            task_type="qg",
            sampling_params=sampling_params,
        )

        # Collect outputs (pad to NUM_QUESTIONS if provider returns fewer)
        outputs = [synthetic_dataset[i]["output"] for i in range(len(synthetic_dataset))]
        if len(outputs) < NUM_QUESTIONS:
            outputs += [""] * (NUM_QUESTIONS - len(outputs))

        rec = {
            "dataset": row["dataset"],
            "index_in_dataset": row["index_in_dataset"],
            "context": row["context"],
            "length": row["length"],
        }
        for i in range(1, NUM_QUESTIONS + 1):
            rec[f"question{i}"] = outputs[i-1]
        out_records.append(rec)

    # Build and save DataFrame
    out_df = pd.DataFrame(out_records)
    out_df.to_csv(args.out_csv, index=False)
    print(f"[DONE] Saved {len(out_df)} rows x {out_df.shape[1]} columns to {args.out_csv}")

if __name__ == "__main__":
    main()
