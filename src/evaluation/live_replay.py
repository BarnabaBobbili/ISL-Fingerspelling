"""Replay cached validation landmarks. Report compute time separately from CTC commit lag."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.pipeline import ctc
from src.pipeline.continuous import ContinuousModel
from src.pipeline.streaming import StreamingSession

ROOT = Path(__file__).resolve().parents[2]


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--lag", type=int, default=12)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    model = ContinuousModel.load()
    ann = {r["uid"]: r["text"] for r in rows(ROOT / "data/continious-Fingerspelling-dataset/fingerspelling_annotations.csv")}
    refs, outputs, times, lag = [], [], [], []
    for row in rows(ROOT / "cache/final_split.csv"):
        uid = row["uid"]
        if row["split"] != "val" or uid not in ann:
            continue
        d = dict(np.load(ROOT / f"cache/cont_v2/{uid}.npz"))
        refs.append("".join(c for c in ann[uid].lower() if c in ctc.LETTERS))
        session = StreamingSession(model, commit_lag=a.lag)
        for i in range(0, len(d["lm"]), a.stride):
            rec = dict(lm=d["lm"][i], present=d["present"][i], wh=d["wh"])
            start = perf_counter()
            session.step(rec, i / 30)
            times.append((perf_counter() - start) * 1000)
        outputs.append(session.flush().replace(" ", "").lower())
        lag.extend(session.latencies)
        if len(outputs) == a.limit:
            break
    print(vars(a), len(outputs), "clips", len(times), "steps, ms mean/p95",
          np.mean(times), np.percentile(times, 95), "median lag s", np.median(lag) / 30,
          "CER", ctc.cer(outputs, refs))


if __name__ == "__main__":
    main()
