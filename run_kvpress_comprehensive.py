#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unified KVPress runner WITH Duo & SimLayerKV real-ratio export (wide CSVs) and
multi-GPU concurrency (one pipeline per CUDA device; each (press,rate) pinned to a GPU).

- DuoAttentionPress: writes ratios to --out-rates-duo (wide).
- SimLayerKVPress:   writes ratios to --out-rates-simlayerkv (wide), same layout.

Main --out drops 'context' and all 'question*' columns (answers-only).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Tuple, Optional, Union

import pandas as pd

from transformers import pipeline
from kvpress import (
    KVzipPress,
    DuoAttentionPress,
    SnapKVPress,
    KnormPress,
    ObservedAttentionPress,
    ThinKPress,
    SimLayerKVPress,
    FinchPress,
)

MAX_Q = 43
QUESTION_PREFIX = "question"
BASE_COLS = ["dataset", "index_in_dataset", "context", "length", "num_questions"]

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
DEFAULT_EOS_PAD_ID = 128001  # Llama 3.* eos; safe as pad


# ----------------------- Utilities -----------------------
def _rate_tag(rate: float) -> str:
    # 0.75 -> "0p75", 0.5 -> "0p5", 1.0 -> "1p0"
    s = f"{rate:.4f}".rstrip("0").rstrip(".")
    if "." not in s:
        s = f"{s}.0"
    return s.replace(".", "p")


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


# def build_prompt(context: str, question: str) -> str:
#     ctx = (context or "").strip()
#     q = (question or "").strip()
#     return (
#         "You are a precise assistant. Use only the provided context to answer the question.\n"
#         "Output only the answer itself — no notes, explanations, or repeated words.\n"
#         "If the context does not include the answer, respond exactly with 'UNKNOWN'.\n\n"
#         f"Context:\n{ctx}\n\n"
#         f"Question: {q}\n\n"
#         "Answer:"
#     )


def _dtype_from_str(s: Optional[str]):
    if not s or s == "none":
        return None
    try:
        import torch  # type: ignore
        return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(s)
    except Exception:
        return None


def _parse_rates(s: str) -> List[float]:
    if not s:
        return []
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok:
            out.append(float(tok))
    return out


def _available_cuda_devices() -> List[int]:
    try:
        import torch
        if torch.cuda.is_available():
            return list(range(torch.cuda.device_count()))
    except Exception:
        pass
    return []


# ----------------- GenPipe wrapper -----------------
import threading


class GenPipe:
    """A thin wrapper that couples an HF pipeline with a lock (thread-safe)."""
    def __init__(self, pipe):
        self.pipe = pipe
        self.lock = threading.Lock()


def mk_kvpress_pipe(model: str, torch_dtype: Optional[str], device: Union[int, str]) -> GenPipe:
    """
    Build a pipeline on a specific device (GPU index int, 'cuda:X', or -1 for CPU).
    Do NOT pass device='auto' (invalid). For sharded models you'd use device_map='auto'
    but that would defeat per-GPU concurrency.
    """
    dtype = _dtype_from_str(torch_dtype)
    p = pipeline(
        "kv-press-text-generation",
        model=model,
        torch_dtype=dtype,
        device=device,          # e.g., 0, 1, "cuda:0", or -1 for CPU
        model_kwargs={"attn_implementation": "eager"},  # uncomment if needed
    )
    return GenPipe(p)


# ------------- generation helpers -------------
def generate_with_press(genpipe: GenPipe, context: str, question: str, press, temperature: float) -> str:
    """Generic generation that returns only the answer string."""
    with genpipe.lock:
        res = genpipe.pipe(
            context,
            question=question,
            press=press,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else 1.0,
            eos_token_id=DEFAULT_EOS_PAD_ID,
            pad_token_id=DEFAULT_EOS_PAD_ID,
        )
    return (res.get("answer", "") or "").strip()


def generate_duo_with_ratio(genpipe: GenPipe, context: str, question: str, press: DuoAttentionPress, temperature: float):
    """Return (answer, real_ratio) by popping Duo's last logged ratio."""
    with genpipe.lock:
        res = genpipe.pipe(
            context,
            question=question,
            press=press,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else 1.0,
            eos_token_id=DEFAULT_EOS_PAD_ID,
            pad_token_id=DEFAULT_EOS_PAD_ID,
        )
        ratios = press.pop_logged_ratios() if hasattr(press, "pop_logged_ratios") else []
    ans = (res.get("answer", "") or "").strip()
    real_ratio = float('nan')
    if ratios:
        real_ratio = float(ratios[-1])
    return ans, real_ratio


def generate_press_with_ratio(genpipe: GenPipe, context: str, question: str, press, temperature: float):
    """Generic version for presses that implement pop_logged_ratios() (e.g., SimLayerKV)."""
    with genpipe.lock:
        res = genpipe.pipe(
            context,
            question=question,
            press=press,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else 1.0,
            eos_token_id=DEFAULT_EOS_PAD_ID,
            pad_token_id=DEFAULT_EOS_PAD_ID,
        )
        ratios = press.pop_logged_ratios() if hasattr(press, "pop_logged_ratios") else []
    ans = (res.get("answer", "") or "").strip()
    real_ratio = float('nan')
    if ratios:
        real_ratio = float(ratios[-1])
    return ans, real_ratio


# ----------------------- Output helpers -----------------------
def _load_done_ids(out_csv: str) -> set:
    try:
        if os.path.exists(out_csv) and os.path.getsize(out_csv) > 0:
            tmp = pd.read_csv(out_csv, usecols=["dataset", "index_in_dataset"])
            return set(zip(tmp["dataset"].astype(str), tmp["index_in_dataset"].astype(str)))
    except Exception:
        pass
    return set()


def _init_out_csv(out_csv: str, main_cols: List[str], resume: bool):
    if not resume:
        pd.DataFrame(columns=main_cols).to_csv(out_csv, index=False)
    else:
        if not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0:
            pd.DataFrame(columns=main_cols).to_csv(out_csv, index=False)


def _init_out_rates_duo_csv(out_rates_csv: str, duo_rates: List[float], qmax: int, resume: bool):
    """
    Build header for Duo:
      dataset,index_in_dataset,
      duo_<rate_tag>_ratio_mean, duo_<rate_tag>_ratio_1..qmax
    """
    cols = ["dataset", "index_in_dataset"]
    for r in duo_rates:
        tag = f"duo_{_rate_tag(r)}_ratio"
        cols.append(f"{tag}_mean")
        for i in range(1, qmax + 1):
            cols.append(f"{tag}_{i}")
    if not resume:
        pd.DataFrame(columns=cols).to_csv(out_rates_csv, index=False)
    else:
        if not os.path.exists(out_rates_csv) or os.path.getsize(out_rates_csv) == 0:
            pd.DataFrame(columns=cols).to_csv(out_rates_csv, index=False)
    return cols  # return exact header order


def _init_out_rates_sim_csv(out_rates_csv: str, sim_rates: List[float], qmax: int, resume: bool):
    """
    Build header for SimLayerKV:
      dataset,index_in_dataset,
      simlayerkv_<rate_tag>_ratio_mean, simlayerkv_<rate_tag>_ratio_1..qmax
    """
    cols = ["dataset", "index_in_dataset"]
    for r in sim_rates:
        tag = f"simlayerkv_{_rate_tag(r)}_ratio"
        cols.append(f"{tag}_mean")
        for i in range(1, qmax + 1):
            cols.append(f"{tag}_{i}")
    if not resume:
        pd.DataFrame(columns=cols).to_csv(out_rates_csv, index=False)
    else:
        if not os.path.exists(out_rates_csv) or os.path.getsize(out_rates_csv) == 0:
            pd.DataFrame(columns=cols).to_csv(out_rates_csv, index=False)
    return cols


def precreate_output_columns(df: pd.DataFrame,
                             selections: Dict[str, List[float]]) -> pd.DataFrame:
    """Batch-create missing columns to avoid fragmentation; return a new DataFrame."""
    qmax = _detect_qmax(df.columns)
    qmax = max(qmax, 1)

    newcols: Dict[str, pd.Series] = {}

    # Baseline answer columns
    for i in range(1, qmax + 1):
        bcol = f"base_answer{i}"
        if bcol not in df.columns and bcol not in newcols:
            newcols[bcol] = pd.Series([""] * len(df), index=df.index, dtype="object")

    # Per (press,rate) answers
    for name, rates in selections.items():
        for rate in rates:
            tag = f"{name}_{_rate_tag(rate)}"
            for i in range(1, qmax + 1):
                col = f"{tag}_answer{i}"
                if col not in df.columns and col not in newcols:
                    newcols[col] = pd.Series([""] * len(df), index=df.index, dtype="object")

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
                q_indices = [i for i in range(1, min(nq_val, global_qmax, MAX_Q) + 1)]
        except Exception:
            pass
    q_indices = [i for i in q_indices if f"{QUESTION_PREFIX}{i}" in row.index]
    return q_indices


# ---------------------- Main ----------------------
def main():
    from concurrent.futures import ThreadPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Input CSV path.")
    ap.add_argument("--out", dest="out_csv", required=True,
                    help="Main output CSV path (answers, base cols; NO context/question*).")
    ap.add_argument("--out-rates-duo", dest="out_rates_duo_csv", default="",
                    help=("Wide CSV for Duo ratios: dataset,index_in_dataset,"
                          "duo_<rate>_ratio_mean,duo_<rate>_ratio_1..43 (per each Duo rate)"))
    ap.add_argument("--out-rates-simlayerkv", dest="out_rates_sim_csv", default="",
                    help=("Wide CSV for SimLayerKV ratios: dataset,index_in_dataset,"
                          "simlayerkv_<rate>_ratio_mean,simlayerkv_<rate>_ratio_1..43 (per each SimLayerKV rate)"))

    ap.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--torch-dtype", type=str, default="bfloat16",
                    choices=["bfloat16", "float16", "float32", "none"])
    ap.add_argument("--temperature", type=float, default=0.0)

    # Which presses to run (comma-separated keys)
    ap.add_argument(
        "--use",
        type=str,
        default="kvzip0,duo,kvzip",
        help=("Comma-separated press keys to run. Supported: "
              "kvzip0,kvzip,duo,snapkv,knorm,observed,think,simlayerkv,finch")
    )

    # Per-press rate strings (empty disables that press unless it's kvzip0)
    ap.add_argument("--rates-kvzip", type=str, default="0.70,0.50,0.30")
    ap.add_argument("--rates-duo", type=str, default="0.75,0.50,0.25")
    ap.add_argument("--rates-snapkv", type=str, default="0.7,0.5,0.3")
    ap.add_argument("--rates-knorm", type=str, default="0.3")
    ap.add_argument("--rates-observed", type=str, default="0.3")
    ap.add_argument("--rates-think", type=str, default="0.3")
    ap.add_argument("--rates-simlayerkv", type=str, default="0.9,0.6,0.3")  # used when simlayerkv is selected
    ap.add_argument("--rates-finch", type=str, default="0.3")
    # kvzip0 ignores provided rates and always runs with [0.0]

    ap.add_argument("--max-rows", type=int, default=0, help="If >0, limit number of input rows processed.")
    ap.add_argument("--resume", action="store_true",
                    help="If set, previously written rows found in --out are skipped; files are appended to.")

    args = ap.parse_args()

    # Normalize selection
    requested = [x.strip().lower() for x in args.use.split(",") if x.strip()]
    supported = {"kvzip0","kvzip","duo","snapkv","knorm","observed","think","simlayerkv","finch"}
    for x in requested:
        if x not in supported:
            raise ValueError(f"Unknown press key '{x}'. Supported: {sorted(supported)}")

    # ---- FAIL FAST on missing ratio CSV paths when press selected ----
    if "duo" in requested and not args.out_rates_duo_csv:
        raise ValueError("--out-rates-duo must be set when using 'duo'")
    if "simlayerkv" in requested and not args.out_rates_sim_csv:
        raise ValueError("--out-rates-simlayerkv must be set when using 'simlayerkv'")

    # Build per-press rates
    selections: Dict[str, List[float]] = {}
    if "kvzip0" in requested:
        selections["kvzip0"] = [0.0]  # forced
    if "kvzip" in requested:
        rs = _parse_rates(args.rates_kvzip)
        if not rs:
            raise ValueError("kvzip selected but --rates-kvzip is empty.")
        selections["kvzip"] = rs
    if "duo" in requested:
        rs = _parse_rates(args.rates_duo)
        if not rs:
            raise ValueError("duo selected but --rates-duo is empty.")
        selections["duo"] = rs
    if "snapkv" in requested:
        rs = _parse_rates(args.rates_snapkv)
        if not rs:
            raise ValueError("snapkv selected but --rates-snapkv is empty.")
        selections["snapkv"] = rs
    if "knorm" in requested:
        rs = _parse_rates(args.rates_knorm)
        if not rs:
            raise ValueError("knorm selected but --rates-knorm is empty.")
        selections["knorm"] = rs
    if "observed" in requested:
        rs = _parse_rates(args.rates_observed)
        if not rs:
            raise ValueError("observed selected but --rates-observed is empty.")
        selections["observed"] = rs
    if "think" in requested:
        rs = _parse_rates(args.rates_think)
        if not rs:
            raise ValueError("think selected but --rates-think is empty.")
        selections["think"] = rs
    if "simlayerkv" in requested:
        rs = _parse_rates(args.rates_simlayerkv)
        if not rs:
            raise ValueError("simlayerkv selected but --rates-simlayerkv is empty.")
        selections["simlayerkv"] = rs
    if "finch" in requested:
        rs = _parse_rates(args.rates_finch)
        if not rs:
            raise ValueError("finch selected but --rates-finch is empty.")
        selections["finch"] = rs

    # Load input
    df_in = pd.read_csv(args.in_csv)
    if args.max_rows and args.max_rows > 0:
        df_in = df_in.iloc[: args.max_rows].copy()
    df = df_in.copy()

    # Detect questions and pre-create answer columns
    global_qmax = _detect_qmax(df.columns)
    if global_qmax == 0:
        raise ValueError("No question columns detected. Expect columns named question1..question43.")
    df = precreate_output_columns(df, selections)

    # Prepare I/O schema
    # Remove 'context' and all 'question*' columns from the OUT CSV
    drop_cols = {"context"}
    main_cols = [c for c in df.columns if not (c in drop_cols or c.startswith(QUESTION_PREFIX))]
    _init_out_csv(args.out_csv, main_cols, resume=args.resume)

    # Prepare Duo header (only when requested)
    duo_rates = selections.get("duo", [])
    out_rates_header_duo = []
    if duo_rates and args.out_rates_duo_csv:
        out_rates_header_duo = _init_out_rates_duo_csv(args.out_rates_duo_csv, duo_rates, global_qmax, resume=args.resume)

    # Prepare SimLayerKV header (only when requested)
    sim_rates = selections.get("simlayerkv", [])
    out_rates_header_sim = []
    if sim_rates and args.out_rates_sim_csv:
        out_rates_header_sim = _init_out_rates_sim_csv(args.out_rates_sim_csv, sim_rates, global_qmax, resume=args.resume)

    # Resume bookkeeping
    done_ids = _load_done_ids(args.out_csv) if args.resume else set()

    # Build press constructors per selection
    def make_press(name: str, rate: float):
        if name == "kvzip0":
            return KVzipPress(compression_ratio=0.0)
        if name == "kvzip":
            return KVzipPress(compression_ratio=rate)
        if name == "duo":
            return DuoAttentionPress(head_compression_ratio=rate)
        if name == "snapkv":
            return SnapKVPress(compression_ratio=rate)
        if name == "knorm":
            return KnormPress(compression_ratio=rate)
        if name == "observed":
            return ObservedAttentionPress(compression_ratio=rate)
        if name == "think":
            return ThinKPress(key_channel_compression_ratio=2 * rate)
        if name == "simlayerkv":
            return SimLayerKVPress(lazy_threshold=rate)
        if name == "finch":
            return FinchPress(compression_ratio=rate)
        raise ValueError(f"Unhandled press name: {name}")

    # Pre-instantiate all presses (one per (name, rate))
    press_map: Dict[Tuple[str, float], object] = {}
    for name, rates in selections.items():
        for r in rates:
            press_map[(name, r)] = make_press(name, r)
            print(f"[INIT] {name} rate={r}", file=sys.stderr)

    # --- Build one shared pipeline per CUDA device (fallback to CPU) ---
    cuda_ids = _available_cuda_devices()
    if not cuda_ids:
        print(f"[{_now()}] [INIT] No CUDA found → using CPU only; runs will be serialized on CPU.", file=sys.stderr)
        genpipes = [mk_kvpress_pipe(args.model, args.torch_dtype, device=-1)]  # CPU
        pipe_descr = ["cpu"]
    else:
        genpipes = []
        pipe_descr = []
        for did in cuda_ids:
            print(f"[{_now()}] [INIT] Building pipeline on cuda:{did} ...", file=sys.stderr)
            genpipes.append(mk_kvpress_pipe(args.model, args.torch_dtype, device=did))
            pipe_descr.append(f"cuda:{did}")
        print(f"[{_now()}] [INIT] {len(genpipes)} GPU pipeline(s) ready: {cuda_ids}", file=sys.stderr)

    num_pipes = len(genpipes)

    # --- Assign each (press, rate) to a pipeline (round-robin across GPUs) ---
    press_pairs = sorted(list(press_map.keys()))  # stable order
    pair_to_pipeidx: Dict[Tuple[str, float], int] = {}
    for i, pair in enumerate(press_pairs):
        pair_to_pipeidx[pair] = i % num_pipes
        name, r = pair
        print(f"[PIN ] {name}@{r} → pipe#{pair_to_pipeidx[pair]} ({pipe_descr[pair_to_pipeidx[pair]]})",
              file=sys.stderr)

    # === Finch isolated pipelines (ONLY for Finch) to avoid mutating shared ones ===
    finch_pipe_override: Dict[Tuple[str, float], GenPipe] = {}
    if "finch" in requested:
        def _device_from_descr(descr: str) -> Union[int, str]:
            if descr == "cpu":
                return -1
            if descr.startswith("cuda:"):
                try:
                    return int(descr.split(":")[1])
                except Exception:
                    pass
            return descr  # fallback

        for (name, rate), press in press_map.items():
            if name != "finch":
                continue
            pipe_idx = pair_to_pipeidx[(name, rate)]
            descr = pipe_descr[pipe_idx]
            device = _device_from_descr(descr)
            # Build a dedicated pipeline on the same device, update only this pipeline
            finch_pipe = mk_kvpress_pipe(args.model, args.torch_dtype, device=device)
            try:
                press.update_model_and_tokenizer(finch_pipe.pipe.model, finch_pipe.pipe.tokenizer)
                print(f"[{_now()}] [FINCH] tokenizer/model updated on dedicated {descr} for finch@{rate}",
                      file=sys.stderr)
            except Exception as e:
                print(f"[{_now()}] [FINCH][WARN] tokenizer/model update failed on {descr}: {e}", file=sys.stderr)
            finch_pipe_override[(name, rate)] = finch_pipe
    # === end Finch isolation ===

    # Thread pool sized to keep GPUs busy without flooding
    total_pairs = sum(len(rates) for rates in selections.values())
    workers_cap = max(1, min(32, max(num_pipes, total_pairs)))
    from concurrent.futures import ThreadPoolExecutor
    exec_pool = ThreadPoolExecutor(max_workers=workers_cap)

    nrows = len(df)
    print(f"[{_now()}] [START] rows={nrows}, qmax={global_qmax}, pairs={total_pairs}, pipes={num_pipes}", file=sys.stderr)

    try:
        import math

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
                # still append consistent empty main row, no ratios row
                df.loc[[ridx], main_cols].to_csv(args.out_csv, index=False, mode="a", header=False)
                print(f"[{_now()}] [DONE] row {ridx+1}/{nrows} (no questions) → appended", file=sys.stderr, flush=True)
                continue

            futures = []
            meta = []  # (name, rate, qi)

            for qi in q_indices:
                qcol = f"{QUESTION_PREFIX}{qi}"
                question = _clean_text(row.get(qcol, ""))
                if not question:
                    # Fill empties for answers; ratios remain NaN
                    if "kvzip0" in selections:
                        df.at[ridx, f"base_answer{qi}"] = ""
                    for name, rates in selections.items():
                        for r in rates:
                            tag = f"{name}_{_rate_tag(r)}"
                            df.at[ridx, f"{tag}_answer{qi}"] = ""
                    continue

                # prompt = build_prompt(context, question)

                for name, rates in selections.items():
                    for r in rates:
                        press = press_map[(name, r)]
                        pipe_idx = pair_to_pipeidx[(name, r)]
                        # Use Finch's dedicated pipeline if present; else the shared one.
                        bound_pipe = finch_pipe_override.get((name, r), genpipes[pipe_idx])

                        if name == "duo":
                            futures.append(exec_pool.submit(
                                generate_duo_with_ratio, bound_pipe, context, question, press, args.temperature
                            ))
                        elif name == "simlayerkv":
                            futures.append(exec_pool.submit(
                                generate_press_with_ratio, bound_pipe, context, question, press, args.temperature
                            ))
                        else:
                            futures.append(exec_pool.submit(
                                generate_with_press, bound_pipe, context, question, press, args.temperature
                            ))
                        meta.append((name, r, qi))

            # Prepare Duo ratio accumulators for this row
            duo_rates_list = selections.get("duo", [])
            duo_ratio_map: Dict[float, List[float]] = {r: [float("nan")] * (global_qmax + 1) for r in duo_rates_list}

            # Prepare SimLayerKV ratio accumulators for this row
            sim_rates_list = selections.get("simlayerkv", [])
            sim_ratio_map: Dict[float, List[float]] = {r: [float("nan")] * (global_qmax + 1) for r in sim_rates_list}

            # Collect results
            for fut, (name, rate, qi) in zip(futures, meta):
                tag = f"{name}_{_rate_tag(rate)}"
                if name == "duo":
                    ans, real_ratio = fut.result()
                    df.at[ridx, f"{tag}_answer{qi}"] = ans
                    if rate in duo_ratio_map:
                        duo_ratio_map[rate][qi] = real_ratio
                elif name == "simlayerkv":
                    ans, real_ratio = fut.result()
                    df.at[ridx, f"{tag}_answer{qi}"] = ans
                    if rate in sim_ratio_map:
                        sim_ratio_map[rate][qi] = real_ratio
                else:
                    ans = fut.result()
                    if name == "kvzip0":
                        df.at[ridx, f"base_answer{qi}"] = ans
                    df.at[ridx, f"{tag}_answer{qi}"] = ans

            # ----- Incremental write: main answers row (without context/question*) -----
            df.loc[[ridx], main_cols].to_csv(args.out_csv, index=False, mode="a", header=False)

            # ----- Incremental write: wide Duo-ratios row -----
            if duo_rates_list and out_rates_header_duo:
                row_vals = {k: "" for k in out_rates_header_duo}
                row_vals["dataset"] = ds
                row_vals["index_in_dataset"] = idx_in_ds

                for r in duo_rates_list:
                    tag_prefix = f"duo_{_rate_tag(r)}_ratio"
                    ratios = duo_ratio_map.get(r, [])
                    valid = [x for i, x in enumerate(ratios) if i != 0 and not (isinstance(x, float) and math.isnan(x))]
                    mean_val = (sum(valid) / len(valid)) if valid else float("nan")
                    row_vals[f"{tag_prefix}_mean"] = mean_val
                    for i in range(1, global_qmax + 1):
                        key = f"{tag_prefix}_{i}"
                        val = ratios[i] if i < len(ratios) else float("nan")
                        row_vals[key] = val

                pd.DataFrame([row_vals], columns=out_rates_header_duo).to_csv(
                    args.out_rates_duo_csv, index=False, mode="a", header=False
                )

            # ----- Incremental write: wide SimLayerKV-ratios row -----
            if sim_rates_list and out_rates_header_sim:
                row_vals = {k: "" for k in out_rates_header_sim}
                row_vals["dataset"] = ds
                row_vals["index_in_dataset"] = idx_in_ds

                for r in sim_rates_list:
                    tag_prefix = f"simlayerkv_{_rate_tag(r)}_ratio"
                    ratios = sim_ratio_map.get(r, [])
                    valid = [x for i, x in enumerate(ratios) if i != 0 and not (isinstance(x, float) and math.isnan(x))]
                    mean_val = (sum(valid) / len(valid)) if valid else float("nan")
                    row_vals[f"{tag_prefix}_mean"] = mean_val
                    for i in range(1, global_qmax + 1):
                        key = f"{tag_prefix}_{i}"
                        val = ratios[i] if i < len(ratios) else float("nan")
                        row_vals[key] = val

                pd.DataFrame([row_vals], columns=out_rates_header_sim).to_csv(
                    args.out_rates_sim_csv, index=False, mode="a", header=False
                )

            print(f"[{_now()}] [DONE] row {ridx+1}/{nrows} → appended", file=sys.stderr, flush=True)

        print(f"[{_now()}] [ALL DONE] rows={nrows}", file=sys.stderr)

    finally:
        exec_pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
