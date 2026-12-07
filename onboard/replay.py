"""Replay the test flights of one split through the streaming engine and record every window.

    fast      each flight fed in 0.5 s chunks as fast as possible; per-window compute time by stage. With one worker
              and one BLAS thread this is the single-core latency.
    realtime  each flight fed at wall-clock speed (one 0.5 s chunk every 0.5 s); per window, the delay from the
              arrival of the last sample it needs to its verdict.

Output: results/<tag>_<split>_<mode>/{windows.parquet, run.json}

Example:
    python onboard/replay.py --split R0_f0 --mode fast --tag orin
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd

from engine import STRIDE, Bundle, LoupeStream, run_flight

HERE = os.path.dirname(os.path.abspath(__file__))


def flights_of(split, limit=0):
    I = pd.read_csv(os.path.join(HERE, "bundle", split, "flights.csv"))
    L = list(zip(I.flight_id, I.kind))
    return L[:limit] if limit else L


def one_fast(args):
    split, fid, kind, la, pre = args
    B = Bundle(os.path.join(HERE, "bundle", split))
    df = pd.read_parquet(os.path.join(HERE, "data", split, f"{fid}.parquet"))
    t0 = time.perf_counter()
    W = run_flight(B, df, la, pre)
    W["flight_id"], W["kind"], W["flight_wall_s"] = fid, kind, time.perf_counter() - t0
    return W


def one_realtime(B, split, fid, kind, la, pre):
    df = pd.read_parquet(os.path.join(HERE, "data", split, f"{fid}.parquet"))
    S = LoupeStream(B, la, pre)
    out, late = [], 0
    T0 = time.perf_counter()
    for i in range(0, len(df), STRIDE):
        arrive = T0 + min(i + STRIDE, len(df)) / 100.0  # wall time at which the chunk's last sample exists
        now = time.perf_counter()
        if now < arrive:
            time.sleep(arrive - now)
        else:
            late += 1
        t_in = time.perf_counter()
        recs = S.push(df.iloc[i : i + STRIDE])
        t_out = time.perf_counter()
        for r in recs:
            r.update(flight_id=fid, kind=kind, ready_after_arrival_ms=(t_out - max(arrive, t_in)) * 1e3)
        out += recs
    for r in S.finish():
        r.update(flight_id=fid, kind=kind)
        out.append(r)
    W = pd.DataFrame(out)
    W["late_chunks"] = late
    return W


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="R0_f0")
    ap.add_argument("--mode", default="fast", choices=["fast", "realtime"])
    ap.add_argument("--lookahead", type=float, default=0.5)
    ap.add_argument("--pre-context", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=0, help="first N flights only")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    out = os.path.join(HERE, "results", f"{a.tag}_{a.split}_{a.mode}")
    os.makedirs(out, exist_ok=True)
    F = flights_of(a.split, a.limit)
    t0 = time.time()
    if a.mode == "fast":
        jobs = [(a.split, f, k, a.lookahead, a.pre_context) for f, k in F]
        if a.workers > 1:
            from multiprocessing import Pool

            with Pool(a.workers) as p:
                parts = p.map(one_fast, jobs)
        else:
            parts = [one_fast(j) for j in jobs]
    else:
        B = Bundle(os.path.join(HERE, "bundle", a.split))
        parts = [one_realtime(B, a.split, f, k, a.lookahead, a.pre_context) for f, k in F]
    W = pd.concat(parts, ignore_index=True)
    W.to_parquet(os.path.join(out, "windows.parquet"))
    run = {
        "split": a.split,
        "mode": a.mode,
        "lookahead_s": a.lookahead,
        "pre_context_s": a.pre_context,
        "flights": len(F),
        "windows": len(W),
        "wall_s": time.time() - t0,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "ms_total_median": float(W.ms_total.median()),
        "ms_total_p99": float(W.ms_total.quantile(0.99)),
    }
    json.dump(run, open(os.path.join(out, "run.json"), "w"), indent=1)
    print(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
