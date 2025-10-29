#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run Baseline (rate=0.0 via KVzipPress), DuoAttentionPress, and KVzipPress on each CSV row using real KVPress/HF pipelines.

CHANGES (v7.2):
- Baseline now uses kv-press-text-generation with KVzipPress(compression_ratio=0.0)
  so the call signature is consistent with other compressed methods.
- Preserves existing columns: base_answer{i}; baseline does NOT log ratios.
- Keeps per-row incremental writes and resume behavior.
"""

import argparse
import os
import sys
import time
import math
from typing import Dict, List, Tuple, Optional

import pandas as pd

# External deps
from transformers import pipeline
from kvpress import DuoAttentionPress, KVzipPress

MAX_Q = 43
QUESTION_PREFIX = "question"
BASE_COLS = ["dataset", "index_in_dataset", "context", "length", "num_questions"]

DUO_RATES = [0.75, 0.50, 0.25]
KVZIP_RATES = [0.70, 0.50, 0.30]

# Silence HF noise & pad/eos chatter
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
DEFAULT_EOS_PAD_ID = 128001  # Llama 3.* eos; safe as pad

# ----------------------- Utilities -----------------------

def _rate_tag(rate: float) -> str:
    s = f"{rate:.2f}".rstrip('0').rstrip('.')
    if '.' not in s:
        s = f"{s}.0"
    return s.replace('.', 'p')

def _detect_qmax(columns) -> int:
    qs = []
    for c in columns:
        if isinstance(c, str) and c.startswith(QUESTION_PREFIX):
            suf = c[len(QUESTION_PREFIX):]
            if suf.isdigit():
                qs.append(int(suf))
    if not qs:
        return 0
    return min(MAX_Q, max(qs))

def _clean_text(x) -> str:
    if x is None:
        return ""
    return str(x).strip()

def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

def build_prompt(context: str, question: str) -> str:
    ctx = (context or "").strip()
    q = (question or "").strip()
    return (
        "You are a precise assistant. Use only the provided context to answer the question.\n"
        "Output only the answer itself — no notes, explanations, or repeated words.\n"
        "If the context does not include the answer, respond exactly with 'UNKNOWN'.\n\n"
        f"Context:\n{ctx}\n\n"
        f"Question: {q}\n\n"
        "Answer:"
    )

def _dtype_from_str(s: Optional[str]):
    if not s or s == "none":
        return None
    try:
        import torch  # type: ignore
        return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(s)
    except Exception:
        return None

# ----------------- GenPipe wrapper -----------------

import threading

class GenPipe:
    """A thin wrapper that couples a HF pipeline with a device-specific lock."""
    def __init__(self, pipe, device_str: str):
        self.pipe = pipe
        self.device_str = device_str
        self.lock = threading.Lock()

def mk_kvpress_pipe(model: str, device: str, torch_dtype: Optional[str]) -> GenPipe:
    dtype = _dtype_from_str(torch_dtype)
    dev = device if not device.isdigit() else f"cuda:{device}"
    p = pipeline(
        "kv-press-text-generation",
        model=model,
        device=dev,
        model_kwargs={},
        torch_dtype=dtype,
    )
    return GenPipe(p, dev)

# ------------- generation helpers -------------

def generate_baseline_kvzip0(genpipe: GenPipe, prompt: str, press: KVzipPress, temperature: float) -> str:
    """Baseline via KVzipPress with compression_ratio=0.0 (no compression)."""
    with genpipe.lock:
        res = genpipe.pipe(
            prompt,
            press=press,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else 1.0,
            eos_token_id=DEFAULT_EOS_PAD_ID,
            pad_token_id=DEFAULT_EOS_PAD_ID,
        )
    return (res.get("answer", "") or "").strip()

def generate_duo(genpipe: GenPipe, prompt: str, press: DuoAttentionPress, temperature: float) -> Tuple[str, float]:
    """Return (answer, real_ratio) by popping the last logged ratio after this call."""
    with genpipe.lock:
        res = genpipe.pipe(
            prompt,
            press=press,
            do_sample=False,
            temperature=0,
        )
        ratios = press.pop_logged_ratios()
    ans = (res.get("answer", "") or "").strip()
    real_ratio = float('nan')
    if ratios:
        real_ratio = float(ratios[-1])
    return ans, real_ratio

def generate_kvzip(genpipe: GenPipe, prompt: str, press: KVzipPress, temperature: float) -> str:
    with genpipe.lock:
        res = genpipe.pipe(
            prompt,
            press=press,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else 1.0,
            eos_token_id=DEFAULT_EOS_PAD_ID,
            pad_token_id=DEFAULT_EOS_PAD_ID,
        )
    return (res.get("answer", "") or "").strip()

# ----------------------- Core logic -----------------------

def precreate_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Batch-create missing columns to avoid fragmentation; return a new DataFrame."""
    qmax = _detect_qmax(df.columns)
    qmax = max(qmax, 1)

    newcols: Dict[str, pd.Series] = {}

    # Baseline answers
    for i in range(1, qmax + 1):
        bcol = f"base_answer{i}"
        if bcol not in df.columns and bcol not in newcols:
            newcols[bcol] = pd.Series([""] * len(df), index=df.index, dtype="object")

    # Duo: answers + per-q ratios + per-row mean
    for rate in DUO_RATES:
        tag = f"duo_{_rate_tag(rate)}"
        mean_col = f"{tag}_ratio_mean"
        if mean_col not in df.columns and mean_col not in newcols:
            newcols[mean_col] = pd.Series([math.nan] * len(df), index=df.index, dtype="float64")
        for i in range(1, qmax + 1):
            rcol = f"{tag}_ratio_{i}"
            if rcol not in df.columns and rcol not in newcols:
                newcols[rcol] = pd.Series([math.nan] * len(df), index=df.index, dtype="float64")
            acol = f"{tag}_answer{i}"
            if acol not in df.columns and acol not in newcols:
                newcols[acol] = pd.Series([""] * len(df), index=df.index, dtype="object")

    # KVzip: per-rate answers
    for rate in KVZIP_RATES:
        ktag = f"kvzip_{_rate_tag(rate)}"
        for i in range(1, qmax + 1):
            kcol = f"{ktag}_answer{i}"
            if kcol not in df.columns and kcol not in newcols:
                newcols[kcol] = pd.Series([""] * len(df), index=df.index, dtype="object")

    if newcols:
        df = pd.concat([df, pd.DataFrame(newcols)], axis=1)
        df = df.copy()
    return df

def iter_questions_for_row(row: pd.Series, global_qmax: int) -> List[int]:
    q_indices = list(range(1, global_qmax + 1))
    if "num_questions" in row.index:
        try:
            nq_val = int(str(row["num_questions"]).strip())
            if nq_val > 0:
                q_indices = [i for i in q_indices if i <= min(nq_val, global_qmax, MAX_Q)]
        except Exception:
            pass
    q_indices = [i for i in q_indices if f"{QUESTION_PREFIX}{i}" in row.index]
    return q_indices

def _load_done_ids(out_csv: str) -> set:
    try:
        if os.path.exists(out_csv) and os.path.getsize(out_csv) > 0:
            tmp = pd.read_csv(out_csv, usecols=["dataset", "index_in_dataset"])
            return set(zip(tmp["dataset"].astype(str), tmp["index_in_dataset"].astype(str)))
    except Exception:
        pass
    return set()

def _init_output_files(out_csv: str, out_rates_csv: str, main_cols: List[str], rate_cols: List[str], resume: bool):
    # Create or truncate headers depending on resume flag
    if not resume:
        pd.DataFrame(columns=main_cols).to_csv(out_csv, index=False)
        pd.DataFrame(columns=["dataset", "index_in_dataset"] + rate_cols).to_csv(out_rates_csv, index=False)
    else:
        if not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0:
            pd.DataFrame(columns=main_cols).to_csv(out_csv, index=False)
        if not os.path.exists(out_rates_csv) or os.path.getsize(out_rates_csv) == 0:
            pd.DataFrame(columns=["dataset", "index_in_dataset"] + rate_cols).to_csv(out_rates_csv, index=False)

def main():
    from concurrent.futures import ThreadPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Input CSV path.")
    ap.add_argument("--out", dest="out_csv", required=True, help="Main output CSV path (answers, base cols).")
    ap.add_argument("--out-rates", dest="out_rates_csv", required=True, help="Second output CSV path (rate-related cols).")
    ap.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--torch-dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32", "none"])
    ap.add_argument("--temperature", type=float, default=0.0)

    # Device groups
    ap.add_argument("--devices-base", type=str, required=True,
                    help='Comma-separated GPU ids for Baseline group (round-robin), e.g., "0,1".')
    ap.add_argument("--devices-duo", type=str, required=True,
                    help='Comma-separated 3 GPU ids for Duo in order 0.75,0.50,0.25 (e.g., "2,3,4").')
    ap.add_argument("--devices-kvzip", type=str, required=True,
                    help='Comma-separated 3 GPU ids for KVzip in order 0.70,0.50,0.30 (e.g., "5,6,7").')

    ap.add_argument("--max-rows", type=int, default=0, help="If >0, limit number of input rows processed.")
    ap.add_argument("--resume", action="store_true",
                    help="If set, previously written rows found in --out are skipped; files are appended to.")

    args = ap.parse_args()

    base_devices = [d.strip() for d in args.devices_base.split(",") if d.strip()]
    duo_devices = [d.strip() for d in args.devices_duo.split(",") if d.strip()]
    kvzip_devices = [d.strip() for d in args.devices_kvzip.split(",") if d.strip()]
    if not base_devices:
        raise ValueError("--devices-base must specify at least one GPU id (e.g., '0' or '0,1')")
    if len(duo_devices) != len(DUO_RATES):
        raise ValueError(f"--devices-duo must list exactly {len(DUO_RATES)} GPU ids for rates {DUO_RATES}, got {duo_devices}")
    if len(kvzip_devices) != len(KVZIP_RATES):
        raise ValueError(f"--devices-kvzip must list exactly {len(KVZIP_RATES)} GPU ids for rates {KVZIP_RATES}, got {kvzip_devices}")

    # Load input
    df_in = pd.read_csv(args.in_csv)
    if args.max_rows and args.max_rows > 0:
        df_in = df_in.iloc[: args.max_rows].copy()

    # Start frame (not for full-file write, but to manage columns and in-memory row updates)
    df = df_in.copy()

    # Batch-create columns to define schema
    global_qmax = _detect_qmax(df.columns)
    if global_qmax == 0:
        raise ValueError("No question columns detected. Expect columns named question1..question43.")
    df = precreate_output_columns(df)

    # Build schema/columns for incremental writing
    rate_cols = [c for c in df.columns if c.endswith("_ratio_mean") or "_ratio_" in c]
    main_cols = [c for c in df.columns if c not in rate_cols]
    _init_output_files(args.out_csv, args.out_rates_csv, main_cols, rate_cols, resume=args.resume)

    # Track already-done ids if resuming
    done_ids = _load_done_ids(args.out_csv) if args.resume else set()

    # --- Build device-bound pipelines ---
    print(f"[{_now()}] [INIT] Building pipelines...", file=sys.stderr)

    # Baseline now uses kv-press pipeline with KVzipPress(compression_ratio=0.0)
    base_pairs: List[Tuple[GenPipe, KVzipPress]] = []
    for dev in base_devices:
        gp = mk_kvpress_pipe(args.model, dev, args.torch_dtype)
        press0 = KVzipPress(compression_ratio=0.0)
        base_pairs.append((gp, press0))
        print(f"[INIT] Base (rate=0.0) -> {gp.device_str}", file=sys.stderr)

    duo_map: Dict[float, Tuple[GenPipe, DuoAttentionPress]] = {}
    for rate, dev in zip(DUO_RATES, duo_devices):
        gp = mk_kvpress_pipe(args.model, dev, args.torch_dtype)
        press = DuoAttentionPress(head_compression_ratio=rate)
        duo_map[rate] = (gp, press)
        print(f"[INIT] Duo {rate} -> {gp.device_str}", file=sys.stderr)

    kvzip_map: Dict[float, Tuple[GenPipe, KVzipPress]] = {}
    for rate, dev in zip(KVZIP_RATES, kvzip_devices):
        gp = mk_kvpress_pipe(args.model, dev, args.torch_dtype)
        press = KVzipPress(compression_ratio=rate)
        kvzip_map[rate] = (gp, press)
        print(f"[INIT] KVzip {rate} -> {gp.device_str}", file=sys.stderr)

    nrows = len(df)
    print(f"[{_now()}] [START] rows={nrows}, qmax={global_qmax}", file=sys.stderr)

    # Thread pools: base group RR, and one worker per rate for duo/kvzip
    from concurrent.futures import ThreadPoolExecutor
    exec_base = ThreadPoolExecutor(max_workers=len(base_pairs))
    exec_duo = ThreadPoolExecutor(max_workers=len(DUO_RATES))
    exec_kvz = ThreadPoolExecutor(max_workers=len(KVZIP_RATES))

    rr_base = 0  # RR state for baseline group

    try:
        for ridx in range(nrows):
            row = df.iloc[ridx]
            ds = str(row.get("dataset", ""))
            idx_in_ds = str(row.get("index_in_dataset", ""))
            row_key = (ds, idx_in_ds)

            if args.resume and row_key in done_ids:
                print(f"[{_now()}] [SKIP] row {ridx+1}/{nrows} dataset={ds} id={idx_in_ds}", file=sys.stderr, flush=True)
                continue

            print(f"[{_now()}] [ROW ] {ridx+1}/{nrows} dataset={ds} id={idx_in_ds} ...", file=sys.stderr, flush=True)

            context = _clean_text(row.get("context", ""))
            q_indices = iter_questions_for_row(row, global_qmax)
            if not q_indices:
                pass

            # Per-row accumulators for duo mean
            duo_sums: Dict[float, float] = {r: 0.0 for r in DUO_RATES}
            duo_cnts: Dict[float, int] = {r: 0 for r in DUO_RATES}

            futures = []
            meta = []  # (kind, rate_or_none, qi)

            for qi in q_indices:
                qcol = f"{QUESTION_PREFIX}{qi}"
                question = _clean_text(row.get(qcol, ""))
                if not question:
                    df.at[ridx, f"base_answer{qi}"] = ""
                    for r in DUO_RATES:
                        tag = f"duo_{_rate_tag(r)}"
                        df.at[ridx, f"{tag}_answer{qi}"] = ""
                        df.at[ridx, f"{tag}_ratio_{qi}"] = float("nan")
                    for r in KVZIP_RATES:
                        ktag = f"kvzip_{_rate_tag(r)}"
                        df.at[ridx, f"{ktag}_answer{qi}"] = ""
                    continue

                    # submit baseline
                prompt = build_prompt(context, question)

                bi = rr_base % len(base_pairs); rr_base += 1
                gp0, press0 = base_pairs[bi]
                futures.append(exec_base.submit(generate_baseline_kvzip0, gp0, prompt, press0, args.temperature))
                meta.append(("base", None, qi))

                # Duo submissions
                for r in DUO_RATES:
                    gp, press = duo_map[r]
                    futures.append(exec_duo.submit(generate_duo, gp, prompt, press, args.temperature))
                    meta.append(("duo", r, qi))

                # KVzip submissions
                for r in KVZIP_RATES:
                    gp, press = kvzip_map[r]
                    futures.append(exec_kvz.submit(generate_kvzip, gp, prompt, press, args.temperature))
                    meta.append(("kvzip", r, qi))

            # Collect and write back to df (in-memory)
            for fut, (kind, rate, qi) in zip(futures, meta):
                if kind == "base":
                    ans = fut.result()
                    df.at[ridx, f"base_answer{qi}"] = ans
                elif kind == "duo":
                    ans, real_ratio = fut.result()
                    tag = f"duo_{_rate_tag(rate)}"
                    df.at[ridx, f"{tag}_answer{qi}"] = ans
                    df.at[ridx, f"{tag}_ratio_{qi}"] = real_ratio
                    if not (isinstance(real_ratio, float) and math.isnan(real_ratio)):
                        duo_sums[rate] += float(real_ratio)
                        duo_cnts[rate] += 1
                else:
                    ans = fut.result()
                    ktag = f"kvzip_{_rate_tag(rate)}"
                    df.at[ridx, f"{ktag}_answer{qi}"] = ans

            # finalize mean ratios for this row
            for rate in DUO_RATES:
                tag = f"duo_{_rate_tag(rate)}"
                cnt = duo_cnts[rate]
                mean = float('nan') if cnt == 0 else (duo_sums[rate] / cnt)
                df.at[ridx, f"{tag}_ratio_mean"] = mean

            # ----- Incremental write for this row -----
            row_main = df.loc[[ridx], main_cols]
            row_rates = df.loc[[ridx], ["dataset", "index_in_dataset"] + rate_cols]

            row_main.to_csv(args.out_csv, index=False, mode="a", header=False)
            row_rates.to_csv(args.out_rates_csv, index=False, mode="a", header=False)

            print(f"[{_now()}] [DONE] row {ridx+1}/{nrows} → appended to main & rates", file=sys.stderr, flush=True)

        print(f"[{_now()}] [ALL DONE] rows={nrows}", file=sys.stderr)

    finally:
        exec_base.shutdown(wait=True)
        exec_duo.shutdown(wait=True)
        exec_kvz.shutdown(wait=True)

if __name__ == "__main__":
    main()
